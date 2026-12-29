// SPDX-License-Identifier: MPL-2.0
//! Platform-independent math for anything that is hashed or compared across machines
//! (authored particle seeds, procedural test meshes, deterministic vehicle/terrain sims).
//! Uses only IEEE-754 `+ - * /`, `sqrt`, and `round`, which produce identical bits on
//! x86_64 and aarch64 in every build profile.

use bevy_math::{Quat, Vec3};

const PI: f64 = std::f64::consts::PI;
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const FRAC_PI_6: f64 = std::f64::consts::FRAC_PI_6;
const SQRT_3: f64 = 1.732_050_807_568_877_2_f64;
const TAN_FRAC_PI_12: f64 = 0.267_949_192_431_122_7_f64;

fn sin_cos_f64(xd: f64) -> (f64, f64) {
    let k = (xd / HALF_PI).round();
    let r = xd - k * HALF_PI;
    let r2 = r * r;
    // Horner forms of the Taylor series to r^17 / r^16 (error < 1e-17 for |r| <= pi/4).
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 * (1.0 / 355_687_428_096_000.0)))))))));
    let c = 1.0
        + r2 * (-1.0 / 2.0
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0
                                    + r2 * (1.0 / 20_922_789_888_000.0))))))));
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

fn atan_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return HALF_PI.copysign(x);
    }
    let neg = x < 0.0;
    let mut t = x.abs();
    let inv = t > 1.0;
    if inv {
        t = 1.0 / t;
    }
    let shift = t > TAN_FRAC_PI_12;
    if shift {
        t = (t * SQRT_3 - 1.0) / (SQRT_3 + t);
    }
    let t2 = t * t;
    // Alternating Taylor series to t^25; for |t| <= tan(pi/12), truncation error < 1.3e-17.
    let mut r = t
        * (1.0
            + t2 * (-1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (-1.0 / 7.0
                        + t2 * (1.0 / 9.0
                            + t2 * (-1.0 / 11.0
                                + t2 * (1.0 / 13.0
                                    + t2 * (-1.0 / 15.0
                                        + t2 * (1.0 / 17.0
                                            + t2 * (-1.0 / 19.0
                                                + t2 * (1.0 / 21.0
                                                    + t2 * (-1.0 / 23.0
                                                        + t2 * (1.0 / 25.0)))))))))))));
    if shift {
        r += FRAC_PI_6;
    }
    if inv {
        r = HALF_PI - r;
    }
    if neg { -r } else { r }
}

fn atan2_f64(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 {
        if x.is_infinite() && y.is_infinite() {
            (std::f64::consts::FRAC_PI_4).copysign(y)
        } else {
            atan_f64(y / x)
        }
    } else if x < 0.0 {
        if x.is_infinite() && y.is_infinite() {
            (3.0 * std::f64::consts::FRAC_PI_4).copysign(y)
        } else if y.is_sign_negative() {
            atan_f64(y / x) - PI
        } else {
            atan_f64(y / x) + PI
        }
    } else if y > 0.0 {
        HALF_PI
    } else if y < 0.0 {
        -HALF_PI
    } else if x.is_sign_negative() {
        PI.copysign(y)
    } else {
        0.0_f64.copysign(y)
    }
}

fn acos_f64(x: f64) -> f64 {
    if x.abs() > 1.0 || x.is_nan() {
        return f64::NAN;
    }
    atan2_f64((1.0 - x * x).max(0.0).sqrt(), x)
}

/// Sine and cosine that give the same bits on every platform and build profile.
///
/// `f32::sin`/`cos` call the platform libm (Apple and glibc round differently, and debug and
/// release builds can differ too), which made particle seeds and Tessera test meshes differ between the Mac and Linux.
/// This uses only `+ - * /` and `round` in `f64` (Rust never fuses or reorders them), reducing to
/// `|r| <= pi/4` and summing Taylor terms well past `f32` precision before rounding to `f32`.
pub fn det_sin_cos(x: f32) -> (f32, f32) {
    let (sin, cos) = sin_cos_f64(x as f64);
    (sin as f32, cos as f32)
}

/// `det_sin_cos(x).0`.
pub fn det_sin(x: f32) -> f32 {
    det_sin_cos(x).0
}

/// `det_sin_cos(x).1`.
pub fn det_cos(x: f32) -> f32 {
    det_sin_cos(x).1
}

/// Bit-exact tangent using pure `f64` `sin_cos_f64` and IEEE-754 division.
pub fn det_tan(x: f32) -> f32 {
    let (s, c) = sin_cos_f64(x as f64);
    (s / c) as f32
}

/// Bit-exact arctangent using pure `f64` range reduction and Taylor polynomial.
pub fn det_atan(x: f32) -> f32 {
    atan_f64(x as f64) as f32
}

/// Bit-exact two-argument arctangent using pure `f64` arithmetic.
pub fn det_atan2(y: f32, x: f32) -> f32 {
    atan2_f64(y as f64, x as f64) as f32
}

/// Bit-exact arccosine using pure `f64` `sqrt` and `atan2_f64`.
pub fn det_acos(x: f32) -> f32 {
    acos_f64(x as f64) as f32
}

/// Bit-exact hypotenuse using IEEE-754 `f64` squares and `sqrt`.
pub fn det_hypot(a: f32, b: f32) -> f32 {
    if a.is_infinite() || b.is_infinite() {
        return f32::INFINITY;
    }
    let ad = a as f64;
    let bd = b as f64;
    (ad * ad + bd * bd).sqrt() as f32
}

/// Bit-exact cube root using pure `f64` exponent seed and Newton-Raphson iterations.
pub fn det_cbrt(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let neg = x < 0.0;
    let xd = (x as f64).abs();
    // Exponent divide-by-3 bit hack gives ~2% initial accuracy across all finite f32 values.
    let mut y = f64::from_bits(xd.to_bits() / 3 + 0x2a9f_7893_0000_0000);
    for _ in 0..6 {
        y = (2.0 * y + xd / (y * y)) / 3.0;
    }
    (if neg { -y } else { y }) as f32
}

/// Bit-exact `Quat::from_rotation_y` using `sin_cos_f64`.
pub fn det_quat_from_rotation_y(angle: f32) -> Quat {
    let (s, c) = sin_cos_f64(angle as f64 * 0.5);
    Quat::from_xyzw(0.0, s as f32, 0.0, c as f32)
}

/// Bit-exact `Quat::from_axis_angle` using `sin_cos_f64`.
pub fn det_quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    let (s, c) = sin_cos_f64(angle as f64 * 0.5);
    let v = axis * (s as f32);
    Quat::from_xyzw(v.x, v.y, v.z, c as f32)
}

/// Bit-exact `Quat::from_scaled_axis` using `sin_cos_f64`.
pub fn det_quat_from_scaled_axis(v: Vec3) -> Quat {
    let angle = v.length();
    if angle == 0.0 {
        Quat::IDENTITY
    } else {
        det_quat_from_axis_angle(v / angle, angle)
    }
}

/// Bit-exact `Quat::slerp` using pure `f64` `acos_f64` and `sin_cos_f64`.
pub fn det_quat_slerp(from: Quat, mut to: Quat, s: f32) -> Quat {
    const DOT_THRESHOLD: f32 = 0.9995;
    let mut dot = from.dot(to);
    if dot < 0.0 {
        to = -to;
        dot = -dot;
    }
    if dot > DOT_THRESHOLD {
        let out = from * (1.0 - s) + to * s;
        return out.normalize();
    }
    let theta = acos_f64(dot as f64);
    let sd = s as f64;
    let sin_theta = sin_cos_f64(theta).0;
    let a = (sin_cos_f64(theta * (1.0 - sd)).0 / sin_theta) as f32;
    let b = (sin_cos_f64(theta * sd).0 / sin_theta) as f32;
    from * a + to * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_sin_cos_matches_libm_to_f32_precision() {
        let mut worst = 0.0f32;
        for i in 0..=200_000u32 {
            let x = -20.0 + 40.0 * (i as f32 / 200_000.0);
            let (s, c) = det_sin_cos(x);
            worst = worst.max((s - x.sin()).abs()).max((c - x.cos()).abs());
        }
        assert!(worst <= 2.5e-7, "worst error {worst}");
        assert_eq!(det_sin_cos(0.0), (0.0, 1.0));
    }

    #[test]
    fn det_trig_and_roots_match_libm_to_f32_precision() {
        let mut worst_atan = 0.0f32;
        let mut worst_tan = 0.0f32;
        let mut worst_acos = 0.0f32;
        let mut worst_cbrt = 0.0f32;
        for i in 0..=20_000u32 {
            let t = i as f32 / 20_000.0;
            let x = -10.0 + 20.0 * t;
            worst_atan = worst_atan.max((det_atan(x) - x.atan()).abs());
            let a = -1.3 + 2.6 * t;
            worst_tan = worst_tan.max((det_tan(a) - a.tan()).abs());
            let u = -1.0 + 2.0 * t;
            worst_acos = worst_acos.max((det_acos(u) - u.acos()).abs());
            let c = -8.0 + 16.0 * t;
            worst_cbrt = worst_cbrt.max((det_cbrt(c) - c.cbrt()).abs());
        }
        assert!(worst_atan <= 2.5e-7, "worst_atan {worst_atan}");
        assert!(worst_tan <= 2.0e-6, "worst_tan {worst_tan}");
        assert!(worst_acos <= 5.0e-7, "worst_acos {worst_acos}");
        assert!(worst_cbrt <= 2.5e-7, "worst_cbrt {worst_cbrt}");
        assert_eq!(det_cbrt(0.0), 0.0);
        assert_eq!(det_cbrt(27.0), 3.0);
        assert_eq!(det_cbrt(-8.0), -2.0);
        assert_eq!(det_hypot(3.0, 4.0), 5.0);
        assert_eq!(det_atan2(0.0, 0.0), 0.0);
        assert!((det_atan2(1.0, -1.0) - (1.0_f32).atan2(-1.0)).abs() <= 2.5e-7);
        assert!((det_atan2(-1.0, -1.0) - (-1.0_f32).atan2(-1.0)).abs() <= 2.5e-7);
    }

    #[test]
    fn det_quat_helpers_match_glam() {
        let qy = det_quat_from_rotation_y(0.73);
        assert!((qy - Quat::from_rotation_y(0.73)).length() <= 1e-6);
        let qa = det_quat_from_axis_angle(Vec3::new(0.0, 1.0, 0.0), -0.42);
        assert!((qa - Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), -0.42)).length() <= 1e-6);
        let qs = det_quat_from_scaled_axis(Vec3::new(0.1, -0.2, 0.05));
        assert!((qs - Quat::from_scaled_axis(Vec3::new(0.1, -0.2, 0.05))).length() <= 1e-6);
        let sl = det_quat_slerp(qy, qa, 0.37);
        assert!((sl - qy.slerp(qa, 0.37)).length() <= 1e-6);
    }
}
