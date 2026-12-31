// SPDX-License-Identifier: MPL-2.0
//! Steel and iron in a fire: how fast they heat, what strength is left, and how they glow. What
//! happens to things built of it is in [`frame`](crate::frame).
//!
//! The shares of strength and stiffness are the ones of the European fire design rules for
//! structural steel (EN 1993-1-2, table 3.1), as is the heating rule (section 4.2.5).

use bevy_math::Vec3;

/// Steel starts to run here, K.
pub const MELTS: f32 = 1770.0;
pub(crate) const DENSITY: f32 = 7850.0;
const STEFAN: f32 = 5.67e-8;
/// Heat that melting takes up, as kelvin of warming.
const MELT_HEAT: f32 = 360.0;

/// EN 1993-1-2 table 3.1 yield strength reduction at 400..=1200 °C in 100 °C steps.
const STRENGTH: [f32; 9] = [1.0, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.0];
/// EN 1993-1-2 table 3.1 modulus reduction at 100..=1200 °C in 100 °C steps.
const STIFFNESS: [f32; 12] = [1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.0];

#[inline]
fn uniform_table<const N: usize>(t: f32, start_c: f32, values: &[f32; N]) -> f32 {
    if !t.is_finite() {
        return if t == f32::NEG_INFINITY { 1.0 } else { 0.0 };
    }
    let s = (t - (273.15 + start_c)) * 0.01;
    if s <= 0.0 {
        return values[0];
    }
    let last = (N - 1) as f32;
    if s >= last {
        return values[N - 1];
    }
    let i = s as usize;
    let f = s - i as f32;
    values[i] + (values[i + 1] - values[i]) * f
}

/// Share of the yield strength left at `t` kelvin.
#[must_use]
#[inline]
pub fn strength(t: f32) -> f32 {
    uniform_table(t, 400.0, &STRENGTH)
}

/// Share of the stiffness left at `t` kelvin.
#[must_use]
#[inline]
pub fn stiffness(t: f32) -> f32 {
    uniform_table(t, 100.0, &STIFFNESS)
}

/// Heat to warm a kilogram by a kelvin, with the bump where the crystal changes.
#[must_use]
#[inline]
pub fn specific_heat(t: f32) -> f32 {
    if !t.is_finite() {
        return 425.0;
    }
    let c = (t - 273.15).max(0.0);
    if c < 600.0 {
        (425.0 + 0.773 * c - 1.69e-3 * c * c + 2.22e-6 * c * c * c).max(100.0)
    } else if c < 735.0 {
        666.0 + 13002.0 / (738.0 - c)
    } else if c < 900.0 {
        545.0 + 17820.0 / (c - 731.0)
    } else {
        650.0
    }
}

/// Light a hot surface gives off, 1 in red at 1500 K (as `foreplay_veil::Look::fire`). It can first
/// be seen at about 800 K.
#[must_use]
#[inline]
pub fn glow(t: f32) -> Vec3 {
    if !t.is_finite() || t < 750.0 {
        return Vec3::ZERO;
    }
    let x = 1000.0 / t.min(50_000.0) - 1.0 / 1.5;
    Vec3::new(1.0, 0.19 * (-3.2 * x).exp(), 0.012 * (-8.1 * x).exp()) * (-23.2 * x).exp()
}

/// The temperature of one member, taken as even through its thickness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Member {
    /// Surface over volume, 1/m: 2 / thickness for a plate heated on both sides (100 for 20 mm).
    pub thinness: f32,
    /// K
    pub temperature: f32,
    /// Share that has melted.
    pub melted: f32,
}

impl Member {
    /// At outside temperature.
    #[must_use]
    pub fn new(thinness: f32) -> Self {
        Self { thinness, temperature: 293.0, melted: 0.0 }
    }

    /// Stands `dt` seconds in gas at `gas` kelvin that goes past at `speed` m/s. `hurry` makes it
    /// heat that many times faster than in nature: real beams take minutes, films do not.
    pub fn step(&mut self, dt: f32, gas: f32, speed: f32, hurry: f32) {
        const BITS: u32 = 4;
        if !(dt.is_finite()
            && gas.is_finite()
            && speed.is_finite()
            && hurry.is_finite()
            && self.thinness.is_finite()
            && self.temperature.is_finite())
            || dt <= 0.0
            || hurry <= 0.0
            || self.thinness <= 0.0
        {
            return;
        }
        let gas = gas.max(0.0);
        if (gas - self.temperature).abs() < 1e-6 {
            return;
        }
        let dt_sub = dt * hurry / BITS as f32;
        let carried = if speed > 0.0 { 25.0 + 6.0 * speed.powf(0.8) } else { 25.0 };
        let gas_sq = gas * gas;
        let scale = -dt_sub * self.thinness / DENSITY;
        for _ in 0..BITS {
            let t = self.temperature;
            // never past the gas in one go, however thin the member is
            let pull = 0.7 * STEFAN * (gas_sq + t * t) * (gas + t) + carried;
            let arg = scale * pull / specific_heat(t);
            let k = if arg <= -88.0 {
                1.0
            } else if arg >= 0.0 {
                0.0
            } else {
                1.0 - arg.exp()
            };
            self.warm((gas - t) * k);
        }
    }

    /// Adds heat, counted in kelvin of warming, past melting if need be.
    pub fn warm(&mut self, mut by: f32) {
        if !by.is_finite() || by == 0.0 || !self.temperature.is_finite() {
            return;
        }
        self.melted = if self.melted.is_finite() { self.melted.clamp(0.0, 1.0) } else { 0.0 };
        if by > 0.0 {
            let up = by.min((MELTS - self.temperature).max(0.0));
            self.temperature += up;
            by -= up;
            let m = (by / MELT_HEAT).min(1.0 - self.melted);
            self.melted += m;
            self.temperature += by - m * MELT_HEAT;
        } else {
            let down = by.max((MELTS - self.temperature).min(0.0));
            self.temperature += down;
            by -= down;
            let m = (-by / MELT_HEAT).min(self.melted);
            self.melted -= m;
            self.temperature = (self.temperature + by + m * MELT_HEAT).max(0.0);
        }
    }

    #[must_use]
    pub fn strength(&self) -> f32 {
        strength(self.temperature)
    }

    #[must_use]
    pub fn stiffness(&self) -> f32 {
        stiffness(self.temperature)
    }

    #[must_use]
    pub fn glow(&self) -> Vec3 {
        glow(self.temperature)
    }
}
