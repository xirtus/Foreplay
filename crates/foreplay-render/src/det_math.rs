// SPDX-License-Identifier: MPL-2.0
//! Platform-independent math for anything that is hashed or compared across machines
//! (authored particle seeds, procedural test meshes). Uses only IEEE `+ - * /` and `round`,
//! which give the same bits on x86_64 and aarch64 in every build profile.

/// Sine and cosine that give the same bits on every platform and build profile.
///
/// `f32::sin`/`cos` call the platform libm (Apple and glibc round differently, and debug and
/// release builds can differ too), which made particle seeds and Tessera test meshes differ between the Mac and Linux.
/// This uses only `+ - * /` and `round` in `f64` (Rust never fuses or reorders them), reducing to
/// `|r| <= pi/4` and summing Taylor terms well past `f32` precision before rounding to `f32`.
pub fn det_sin_cos(x: f32) -> (f32, f32) {
    const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
    let xd = x as f64;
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
    let (sin, cos) = match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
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
}
