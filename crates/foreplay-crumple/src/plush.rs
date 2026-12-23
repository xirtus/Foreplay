// SPDX-License-Identifier: MPL-2.0
//! Soft leather over foam: what makes a seat look good to sit in.
//!
//! [`stuffing`] shapes the pad itself: foam swells between the seams, the leather gathers where it
//! is sewn down, lies in slow ripples and gives where people sit. [`creases`] are the fine folds
//! that sitting leaves in the leather, for the picture only.

use crate::shape::ease;
use bevy_math::{Vec2, Vec3};

/// A place on a pad, metres.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    /// From the middle of the pad to the side.
    pub across: f32,
    /// Along the pad, from the knees to the hips or from the hips to the neck.
    pub along: f32,
    /// To the nearest seam, and how far along that seam.
    pub seam: f32,
    pub on_seam: f32,
    /// How much weight comes here: 0 none, 1 where one sits.
    pub sat: f32,
}

/// Smooth, about -1 to 1, one swing or so per unit.
fn noise(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let at = |x: f32, y: f32| {
        let mut h = ((i.x + x) as i32 as u32).wrapping_mul(0x9e37_79b1) ^ ((i.y + y) as i32 as u32).wrapping_mul(0x85eb_ca77);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        ((h ^ (h >> 15)) >> 8) as f32 / 8_388_608.0 - 1.0
    };
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let row = |y| at(0.0, y) + (at(1.0, y) - at(0.0, y)) * u.x;
    row(0.0) + (row(1.0) - row(0.0)) * u.y
}

/// How far the leather stands out from the plain pad, metres; `fat` is how high the foam swells in
/// the middle of a wide panel (0.012 firm, 0.020 an armchair). The seams lie at 0.
#[must_use]
pub fn stuffing(p: &Spot, fat: f32) -> f32 {
    let d = p.seam.abs();
    // round at the seam, nearly flat in the middle
    let swell = fat * (1.0 - (-d / (1.6 * fat)).exp());
    // Pulled down by the thread the leather has more length than the seam: it gathers in folds a
    // finger wide that run out from the seam, some long, some short.
    let long = 0.010 + 0.010 * (0.5 + 0.5 * noise(Vec2::new(p.on_seam / 0.021, 3.5)));
    let gather = 0.0016 * noise(Vec2::new(p.on_seam / 0.0085, 0.5 + d / 0.05)) * (d / 0.004).min(1.0) * (-d / long).exp();
    // slow ripples from side to side, more where one sits
    let away = ease(0.004, 0.030, d);
    let ripple = away * (0.0009 + 0.0014 * p.sat) * noise(Vec2::new(p.across / 0.13 + 7.0, p.along / 0.032));
    swell + gather + ripple - 0.012 * p.sat * away
}

/// Fine folds from sitting, metres below the leather: thin valleys that run from side to side,
/// close together in some places and missing in others. `p` is in the space of the part as made,
/// `facing` its outward direction there, `px` the width of a pixel.
#[must_use]
pub fn creases(p: Vec3, facing: Vec3, px: f32) -> f32 {
    // not on the sides of the seat, which nobody sits on
    let sat = ease(0.75, 0.35, facing.x.abs());
    let clear = ease(0.004, 0.0012, px);
    if sat * clear <= 0.0 {
        return 0.0;
    }
    let along = p.z - p.y;
    let bend = noise(Vec2::new(p.x / 0.045, along / 0.06)) * 0.007 + noise(Vec2::new(p.x / 0.014 + 5.0, along / 0.02)) * 0.0016;
    let folds = |far: f32, long: f32, own: f32| {
        let v = noise(Vec2::new(p.x / long + own, (along + bend) / far)).abs();
        ease(0.16, 0.0, v)
    };
    let here = ease(-0.15, 0.45, noise(Vec2::new(p.x / 0.09 + 2.0, along / 0.07)));
    -sat * clear * here * (0.00032 * folds(0.011, 0.060, 0.0) + 0.00014 * folds(0.0045, 0.022, 9.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foam_swells_between_seams_and_lies_low_on_them() {
        let at = |seam: f32, on_seam: f32, sat: f32| stuffing(&Spot { across: 0.05, along: 0.2, seam, on_seam, sat }, 0.013);
        for k in 0..200 {
            let s = k as f32 * 0.0031;
            assert!(at(0.0, s, 0.0).abs() < 1e-6, "a seam lies where it was drawn");
            assert!((at(0.05, s, 0.0) - 0.013).abs() < 0.003);
            assert!(at(0.05, s, 1.0) < at(0.05, s, 0.0) - 0.006, "it gives where one sits");
        }
    }

    #[test]
    fn creases_are_shallow_and_leave_the_sides_alone() {
        let (mut most, mut n) = (0.0f32, 0);
        for k in 0..20_000 {
            let p = Vec3::new((k as f32 * 0.618).fract() * 0.4, 0.5, (k as f32 * 0.755).fract() * 0.5);
            let c = creases(p, Vec3::Y, 0.0003);
            assert!(c <= 0.0);
            assert_eq!(creases(p, Vec3::X, 0.0003), 0.0);
            assert_eq!(creases(p, Vec3::Y, 0.01), 0.0);
            most = most.max(-c);
            n += usize::from(c < -0.0001);
        }
        assert!(most > 0.0003 && most < 0.0008, "{most}");
        assert!((500..6000).contains(&n), "{n} of 20000 places are creased");
    }
}
