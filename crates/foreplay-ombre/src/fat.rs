// SPDX-License-Identifier: MPL-2.0
//! Fat and oil in water: they do not mix, they make drops. How fast a drop goes up, when it is torn,
//! when two become one, and the film they leave under the sky.

use crate::stuff::Water;

/// An oil or a melted fat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oil {
    /// kg/m³.
    pub density: f32,
    /// Pa s.
    pub viscosity: f32,
    /// Pull of its skin against water, N/m.
    pub tension: f32,
    /// How much light bends in it; seawater has 1.339.
    pub index: f32,
}

impl Oil {
    /// Oil of a shark's liver, a good part of it squalene (860 kg/m³).
    pub const LIVER: Self = Self { density: 890.0, viscosity: 0.03, tension: 0.018, index: 1.48 };
    /// Olive oil, for the kitchen.
    pub const OLIVE: Self = Self { density: 912.0, viscosity: 0.080, tension: 0.020, index: 1.468 };
}

const GRAVITY: f32 = 9.81;

/// Speed at which a drop of `radius` metres goes up by itself, m/s. Blood and slime cover its skin,
/// so water sticks to it as to a hard ball (Schiller and Naumann); big drops flatten and go no
/// faster than Davies and Taylor's caps.
#[must_use]
pub fn rise(radius: f32, water: &Water, oil: &Oil) -> f32 {
    if !radius.is_finite()
        || radius <= 0.0
        || !water.density.is_finite()
        || water.density <= 0.0
        || !water.viscosity.is_finite()
        || water.viscosity <= 0.0
        || !oil.density.is_finite()
    {
        return 0.0;
    }
    let light = 1.0 - oil.density / water.density;
    if light <= 0.0 {
        return 0.0;
    }
    let tension = if oil.tension.is_finite() { oil.tension.max(0.0) } else { 0.0 };
    let d = 2.0 * radius;
    let mut v = 2.0 / 9.0 * light * GRAVITY * radius * radius / water.viscosity;
    // drag grows with speed: halve the difference until it fits
    for _ in 0..40 {
        let re = (v * d / water.viscosity).max(1e-9);
        let drag = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
        let fits = (4.0 / 3.0 * light * GRAVITY * d / drag.max(0.44)).max(0.0).sqrt();
        v = 0.5 * (v + fits);
    }
    let most = (2.14 * tension / (water.density * d) + 0.505 * light * GRAVITY * d).max(0.0).sqrt();
    v.min(most)
}

/// The biggest radius that holds together where the water is stretched at `strain` 1/s (small drops,
/// Taylor) and shaken with `stirred` m²/s³ of dying eddies (Hinze).
#[must_use]
pub fn holds(strain: f32, stirred: f32, water: &Water, oil: &Oil) -> f32 {
    if !water.density.is_finite()
        || water.density <= 0.0
        || !water.viscosity.is_finite()
        || water.viscosity <= 0.0
        || !oil.tension.is_finite()
        || oil.tension <= 0.0
    {
        return 0.0;
    }
    let strain = if strain.is_finite() { strain.max(1e-6) } else { 1e-6 };
    let stirred = if stirred.is_finite() { stirred.max(1e-12) } else { 1e-12 };
    let slow = 0.5 * oil.tension / (water.viscosity * water.density * strain);
    let shaken = 0.5 * 0.725 * (oil.tension / water.density).powf(0.6) * stirred.powf(-0.4);
    slow.min(shaken)
}

/// A thread of oil of this radius breaks into drops of this one (Rayleigh: a wave of 9 radii grows
/// fastest).
#[must_use]
pub fn beads(thread: f32) -> f32 {
    if thread.is_finite() && thread > 0.0 { thread * 1.89 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_drops_creep_and_big_ones_level_off() {
        let v = |mm: f32| rise(mm * 0.5e-3, &Water::SEA, &Oil::OLIVE) * 100.0;
        // Stokes for a tenth of a millimetre
        assert!((v(0.1) - 0.0567).abs() < 0.004, "{}", v(0.1));
        // measured crude and vegetable oil drops of 1, 3 and 5 mm: about 2.5-3.5, 7-9, 9-13 cm/s
        assert!((2.2..3.6).contains(&v(1.0)) && (6.5..9.5).contains(&v(3.0)) && (9.0..13.0).contains(&v(5.0)), "{} {} {}", v(1.0), v(3.0), v(5.0));
        assert!(v(12.0) < 16.0 && v(12.0) > v(3.0));
    }

    #[test]
    fn shaking_tears_drops() {
        let (calm, wild) = (holds(1.0, 1e-4, &Water::SEA, &Oil::LIVER), holds(200.0, 1.0, &Water::SEA, &Oil::LIVER));
        assert!(calm > 5e-3 && (1e-4..1e-3).contains(&wild), "{calm} {wild}");
    }

    #[test]
    fn degenerate_oil_and_water_never_nan_or_inf() {
        let heavy = Oil { density: Water::SEA.density + 50.0, ..Oil::LIVER };
        let bad_water = Water { density: 0.0, viscosity: 0.0 };
        for r in [0.0, -1e-3, f32::NAN, f32::INFINITY, 1e-3] {
            let v1 = rise(r, &Water::SEA, &heavy);
            let v2 = rise(r, &bad_water, &Oil::LIVER);
            let v3 = rise(r, &Water::SEA, &Oil { tension: f32::NAN, ..Oil::LIVER });
            assert!(v1.is_finite() && v1 >= 0.0, "heavy r={r}: {v1}");
            assert_eq!(v2, 0.0, "bad_water r={r}: {v2}");
            assert!(v3.is_finite() && v3 >= 0.0, "nan tension r={r}: {v3}");
            assert!(beads(r).is_finite() && beads(r) >= 0.0);
        }
        assert_eq!(rise(1e-3, &Water::SEA, &heavy), 0.0);
        assert_eq!(holds(f32::NAN, f32::NAN, &bad_water, &Oil::LIVER), 0.0);
        assert!(holds(f32::NAN, -1.0, &Water::SEA, &Oil::LIVER).is_finite());
    }
}
