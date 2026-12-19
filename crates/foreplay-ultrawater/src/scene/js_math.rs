//! JavaScript number helpers whose exact rounding the procedural meshes and
//! physics depend on (V8 semantics), so CPU outputs stay bit-identical to node.

/// V8 `Math.hypot(...values)`: scale by the largest magnitude and sum the
/// squares with Kahan compensation (`MathHypot` in V8's `math.tq`).
pub fn hypot(values: &[f64]) -> f64 {
    let mut max = 0.0f64;
    let mut nan = false;
    for &v in values {
        let a = v.abs();
        if a.is_infinite() {
            return f64::INFINITY;
        }
        if a.is_nan() {
            nan = true;
        } else if a > max {
            max = a;
        }
    }
    if nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    if values.len() == 1 {
        return max;
    }
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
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
pub fn hypot2(a: f64, b: f64) -> f64 {
    hypot(&[a, b])
}

/// `Math.hypot(a, b, c)`.
pub fn hypot3(a: f64, b: f64, c: f64) -> f64 {
    hypot(&[a, b, c])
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

/// `Math.sin` (fdlibm, as V8).
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

/// `Math.cos` (fdlibm, as V8).
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}
