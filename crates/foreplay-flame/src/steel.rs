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

fn table(t: f32, rows: &[(f32, f32)]) -> f32 {
    let c = t - 273.15;
    if c <= rows[0].0 {
        return rows[0].1;
    }
    for w in rows.windows(2) {
        if c <= w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (c - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    0.0
}

/// Share of the yield strength left at `t` kelvin.
#[must_use]
pub fn strength(t: f32) -> f32 {
    table(t, &[(400.0, 1.0), (500.0, 0.78), (600.0, 0.47), (700.0, 0.23), (800.0, 0.11), (900.0, 0.06), (1000.0, 0.04), (1100.0, 0.02), (1200.0, 0.0)])
}

/// Share of the stiffness left at `t` kelvin.
#[must_use]
pub fn stiffness(t: f32) -> f32 {
    table(t, &[(100.0, 1.0), (200.0, 0.9), (300.0, 0.8), (400.0, 0.7), (500.0, 0.6), (600.0, 0.31), (700.0, 0.13), (800.0, 0.09), (900.0, 0.0675), (1000.0, 0.045), (1100.0, 0.0225), (1200.0, 0.0)])
}

/// Heat to warm a kilogram by a kelvin, with the bump where the crystal changes.
#[must_use]
pub fn specific_heat(t: f32) -> f32 {
    let c = t - 273.15;
    if c < 600.0 {
        425.0 + 0.773 * c - 1.69e-3 * c * c + 2.22e-6 * c * c * c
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
pub fn glow(t: f32) -> Vec3 {
    if t < 750.0 {
        return Vec3::ZERO;
    }
    let x = 1000.0 / t - 1.0 / 1.5;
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
        let dt = dt * hurry / BITS as f32;
        for _ in 0..BITS {
            let t = self.temperature;
            let carried = 25.0 + 6.0 * speed.max(0.0).powf(0.8);
            // never past the gas in one go, however thin the member is
            let pull = 0.7 * STEFAN * (gas * gas + t * t) * (gas + t) + carried;
            let k = 1.0 - (-dt * pull * self.thinness / (DENSITY * specific_heat(t))).exp();
            self.warm((gas - t) * k);
        }
    }

    /// Adds heat, counted in kelvin of warming, past melting if need be.
    pub fn warm(&mut self, mut by: f32) {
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
            self.temperature += by + m * MELT_HEAT;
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
