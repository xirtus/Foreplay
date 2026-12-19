//! JS number helpers shared by the CPU geometry builders (groves, pebbles,
//! wrack, intertidal, reef, shoal, gulls). Everything is `f64`, like JS numbers.
//!
//! `Math.sin/cos/atan2/atan/exp/pow` use the fdlibm-derived `libm` crate: on
//! 200k random arguments it equals node's V8 exactly for `atan2`, `exp` and
//! `atan`, and differs from V8's `sin`/`cos`/`pow` by one ulp in under 1% / 4%
//! of cases (the platform libm differs 2-4x more often). After the `f32`
//! conversion of the outputs those cases almost never show.
#![allow(clippy::should_implement_trait)]

/// `Math.sin`.
#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}
/// `Math.cos`.
#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}
/// `Math.atan2(y, x)`.
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}
/// `Math.atan`.
#[inline]
pub fn atan(x: f64) -> f64 {
    libm::atan(x)
}
/// `Math.exp`.
#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}
/// `Math.pow` and the `**` operator.
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// V8's `Math.hypot`: normalise by the largest magnitude, then Kahan-sum the
/// squares (`src/builtins/math.tq`). Not the same rounding as `f64::hypot`.
pub fn hypot(values: &[f64]) -> f64 {
    let mut max = 0.0f64;
    let mut nan = false;
    for &v in values {
        if v.is_nan() {
            nan = true;
        } else if v.abs() > max {
            max = v.abs();
        }
    }
    if max == f64::INFINITY {
        return f64::INFINITY;
    }
    if nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    let (mut sum, mut compensation) = (0.0f64, 0.0f64);
    for &v in values {
        let n = v.abs() / max;
        let summand = n * n - compensation;
        let preliminary = sum + summand;
        compensation = (preliminary - sum) - summand;
        sum = preliminary;
    }
    sum.sqrt() * max
}
/// `Math.hypot(a, b)`.
#[inline]
pub fn hypot2(a: f64, b: f64) -> f64 {
    hypot(&[a, b])
}
/// `Math.hypot(a, b, c)`.
#[inline]
pub fn hypot3(a: f64, b: f64, c: f64) -> f64 {
    hypot(&[a, b, c])
}

/// `Math.fround`.
#[inline]
pub fn fround(x: f64) -> f64 {
    x as f32 as f64
}

/// `Math.sign` (NaN and signed zeros pass through).
#[inline]
pub fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `Math.round`: round half up (towards +Infinity).
#[inline]
pub fn round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

/// JS `Math.min(...)` over finite or infinite (non-NaN) values.
#[inline]
pub fn min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a < b || (a == b && a.is_sign_negative()) { a } else { b }
}
/// JS `Math.max(...)`.
#[inline]
pub fn max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a > b || (a == b && b.is_sign_negative()) { a } else { b }
}

/// The 32-bit LCG every builder uses:
/// `seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2^32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lcg(pub u32);

impl Lcg {
    /// `randomStream(seed)` / `let seed = s`.
    pub fn new(seed: u32) -> Self {
        Lcg(seed)
    }
    /// One draw in [0, 1).
    #[inline]
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 as f64 / 4294967296.0
    }
    /// `vary(n) = n * (rand() * 2 - 1)`.
    #[inline]
    pub fn vary(&mut self, n: f64) -> f64 {
        n * (self.next() * 2.0 - 1.0)
    }
}

/// `Math.acos`.
#[inline]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

/// `Math.imul`-based 32-bit LCG step `(Math.imul(a, s) + c) >>> 0`.
pub fn lcg(seed: u32, a: u32, c: u32) -> u32 {
    seed.wrapping_mul(a).wrapping_add(c)
}

/// sRGB 8-bit channel to linear, as `srgbToLin` / `meshBuilder().color` compute it.
pub fn srgb_to_lin(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// `clamp(x, a, b)` written `Math.max(a, Math.min(b, x))`.
pub fn clamp(x: f64, a: f64, b: f64) -> f64 {
    a.max(b.min(x))
}

/// Smoothstep `ramp(t, a, b)` (routes.js).
pub fn ramp(t: f64, a: f64, b: f64) -> f64 {
    let u = clamp((t - a) / (b - a), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hypot_matches_v8_cases() {
        assert_eq!(hypot2(3.0, 4.0), 5.0);
        assert_eq!(hypot(&[0.0, -0.0]), 0.0);
        assert_eq!(hypot(&[-2.0]), 2.0);
    }
}
