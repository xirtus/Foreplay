//! JS number helpers that the terrain builders need for bit-for-bit parity
//! with V8 (`Math.hypot`, `Math.sign`, `Math.min`/`Math.max` NaN rules, the
//! LCG the upstream modules seed with `Math.imul`).

/// V8's `Math.hypot`: scale by the largest magnitude, Kahan-sum the squares,
/// `sqrt(sum) * max` (differs from libm `hypot` in the last bit).
pub fn hypot(values: &[f64]) -> f64 {
    let mut max = 0.0f64;
    let mut nan = false;
    for &v in values {
        let a = v.abs();
        if a.is_nan() {
            nan = true;
        } else if a > max {
            max = a;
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

/// `Math.sign` (0 for +-0, NaN for NaN).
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

/// `Math.min(a, b)` (NaN-propagating).
#[inline]
pub fn min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// `Math.max(a, b)` (NaN-propagating).
#[inline]
pub fn max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// `Math.min(...values)`.
pub fn min_of(values: &[f64]) -> f64 {
    values.iter().fold(f64::INFINITY, |a, &b| min(a, b))
}

/// `Math.max(...values)`.
pub fn max_of(values: &[f64]) -> f64 {
    values.iter().fold(f64::NEG_INFINITY, |a, &b| max(a, b))
}

/// `smooth(a, b, x)` as the valley/headwaters modules write it.
#[inline]
pub fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = max(0.0, min(1.0, (x - a) / (b - a)));
    t * t * (3.0 - 2.0 * t)
}

/// `mix(a, b, t)`.
#[inline]
pub fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// The upstream LCG: `seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0`,
/// returning `seed / 2^32`.
#[derive(Clone, Copy, Debug)]
pub struct Lcg(pub u32);

impl Lcg {
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f64 {
        // Math.imul wraps to int32; adding 1013904223 as doubles then >>> 0
        // equals the wrapping u32 sum.
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 as f64 / 4294967296.0
    }
}

/// Add `v` (f64) into a `Float32Array` slot, rounding like the JS `+=`.
#[inline]
pub fn add_f32(slot: &mut f32, v: f64) {
    *slot = (*slot as f64 + v) as f32;
}
