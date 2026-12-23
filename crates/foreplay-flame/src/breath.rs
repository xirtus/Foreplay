// SPDX-License-Identifier: MPL-2.0
//! A jet of burning vapour from a mouth, a flame thrower or a broken gas main, and how hot it is
//! along the way.

use bevy_math::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breath {
    pub mouth: Vec3,
    pub towards: Vec3,
    /// How far the flames reach, metres.
    pub reach: f32,
    /// Radius of the mouth.
    pub mouth_radius: f32,
    /// 0 shut, 1 full.
    pub open: f32,
}

/// The gas at one place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gust {
    /// K
    pub temperature: f32,
    /// m/s
    pub speed: f32,
}

impl Breath {
    /// Speed at the mouth. A jet slows as it takes in air, so a far reach needs a fast start.
    #[must_use]
    pub fn speed(&self) -> f32 {
        (9.81 * self.reach).sqrt() * 2.2
    }

    /// Heat and speed at `place`, averaged over the flicker, without anything in the way. Cheap
    /// enough to ask for every member of a tower.
    #[must_use]
    pub fn gust(&self, place: Vec3) -> Gust {
        let d = self.towards.normalize_or(Vec3::X);
        let q = place - self.mouth;
        let along = q.dot(d);
        if along <= 0.0 || self.open <= 0.0 {
            return Gust { temperature: 293.0, speed: 0.0 };
        }
        let aside = (q - d * along).length();
        // the flames fill about one in seven on either side and are hot right up to their rim
        let wide = self.mouth_radius + along * 0.15;
        let near = (-(aside / wide).powi(4)).exp();
        let k = along / self.reach;
        // burning keeps it hot over most of its length
        let core = if k < 0.7 { 1.0 } else { (1.0 - (k - 0.7) / 0.6).max(0.0) };
        Gust { temperature: 293.0 + 1750.0 * near * core * self.open, speed: self.speed() * self.open * near * (self.mouth_radius / wide).clamp(0.15, 1.0) }
    }
}

#[cfg(feature = "gas")]
impl Breath {
    /// What it puts into the gas during one step.
    #[must_use]
    pub fn source(&self) -> Option<crate::gas::Source> {
        use crate::gas::Source;
        if self.open <= 0.0 {
            return None;
        }
        let d = self.towards.normalize_or(Vec3::X);
        let long = self.reach * 0.08 + self.mouth_radius;
        Some(Source {
            to: self.mouth + d * long,
            radius: [self.mouth_radius, self.mouth_radius + long * 0.12],
            velocity: d * self.speed() * self.open,
            grip: 60.0,
            // vapour comes out dark and too rich, and lights up as it meets the air
            heat: 950.0,
            fuel: 5.0 * self.open,
            soot: 1.6,
            rate: 50.0,
            ragged: 1.1,
            rag_size: self.mouth_radius * 0.6,
            ..Source::ball(self.mouth, self.mouth_radius)
        })
    }
}
