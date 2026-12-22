// SPDX-License-Identifier: MPL-2.0
//! A stack of rock beds with dip and folds.

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use super::{fractal, smoothstep};
use crate::noise::{fold_seed_u64, hash2_unit};

/// How the beds under a landscape are laid down.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BedrockConfig {
    pub seed: u64,
    /// Mean thickness of one formation (a massive cliff bed or a soft group).
    pub formation_m: f32,
    /// `0` gives equal formations, `1` very uneven ones.
    pub variation: f32,
    /// Angle of the bedding planes from level.
    pub dip_deg: f32,
    /// Compass direction in which the beds go down: `0` is +X, `90` is +Z.
    pub dip_azimuth_deg: f32,
    pub fold_amplitude_m: f32,
    pub fold_wavelength_m: f32,
    /// Slope the strongest bed can hold.
    pub hard_angle_deg: f32,
    /// Slope the weakest bed can hold.
    pub soft_angle_deg: f32,
}

impl Default for BedrockConfig {
    fn default() -> Self {
        Self {
            seed: 41,
            formation_m: 34.0,
            variation: 0.6,
            dip_deg: 2.0,
            dip_azimuth_deg: 25.0,
            fold_amplitude_m: 8.0,
            fold_wavelength_m: 900.0,
            hard_angle_deg: 78.0,
            soft_angle_deg: 33.0,
        }
    }
}

/// One bed. `base_m` is measured up the stack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bed {
    pub base_m: f32,
    pub thickness_m: f32,
    /// `0` crumbles, `1` stands as a cliff.
    pub hardness: f32,
    /// Position in the palette, `0..=1`.
    pub tone: f32,
}

/// Bed stack ready for queries. The stack repeats above and below its period.
#[derive(Clone, Debug, PartialEq)]
pub struct Bedrock {
    pub config: BedrockConfig,
    beds: Vec<Bed>,
    /// Horizontal run needed to climb from the stack base to each bed base.
    run: Vec<f64>,
    cotangent: Vec<f64>,
    period_m: f64,
    period_run: f64,
    rise: Vec2,
    seed: u32,
}

const FORMATIONS: i32 = 14;

impl Bedrock {
    #[must_use]
    pub fn new(config: BedrockConfig) -> Self {
        let seed = fold_seed_u64(config.seed);
        let pick = |i: i32, k: i32| hash2_unit(i, k, seed);
        let mean = config.formation_m.max(0.5);
        let spread = config.variation.clamp(0.0, 1.0);
        let mut beds = Vec::new();
        let mut base = 0.0_f32;
        let mut add = |thickness: f32, hardness: f32, tone: f32| {
            beds.push(Bed {
                base_m: base,
                thickness_m: thickness,
                hardness: hardness.clamp(0.0, 1.0),
                tone: tone.clamp(0.0, 1.0),
            });
            base += thickness;
        };
        for i in 0..FORMATIONS {
            let size = mean * libm::exp2f((pick(i, 0) * 2.0 - 1.0) * 1.3 * spread);
            let tone = pick(i, 1);
            if i % 2 == 0 {
                // A massive cliff bed, sometimes split by one thin parting.
                let hard = 0.82 + 0.18 * pick(i, 2);
                if pick(i, 3) > 0.55 {
                    let at = 0.3 + 0.4 * pick(i, 4);
                    add(size * at, hard, tone);
                    add(size * 0.05, 0.25, tone * 0.7);
                    add(size * (0.95 - at), hard * 0.96, tone + 0.05);
                } else {
                    add(size, hard, tone);
                }
            } else {
                // A soft group: weak beds with thin ledges of uneven spacing.
                let group = size * 1.35;
                let mut used = 0.0;
                let mut k = 10;
                while used < group {
                    let soft = (0.10 + 0.22 * pick(i, k)) * group;
                    let ledge = (0.02 + 0.07 * pick(i, k + 1)) * group;
                    add(
                        soft,
                        0.04 + 0.22 * pick(i, k + 2),
                        tone + 0.25 * (pick(i, k + 3) - 0.5),
                    );
                    add(
                        ledge,
                        0.5 + 0.42 * pick(i, k + 4),
                        tone + 0.5 * (pick(i, k + 5) - 0.5),
                    );
                    used += soft + ledge;
                    k += 6;
                }
            }
        }
        let hard_angle = config.hard_angle_deg.clamp(5.0, 88.0);
        let soft_angle = config.soft_angle_deg.clamp(3.0, hard_angle);
        let mut run = Vec::with_capacity(beds.len() + 1);
        let mut cotangent = Vec::with_capacity(beds.len());
        let mut total = 0.0_f64;
        for bed in &beds {
            let angle =
                soft_angle + (hard_angle - soft_angle) * smoothstep(0.1, 0.85, bed.hardness);
            let cot = 1.0 / f64::from(angle).to_radians().tan();
            run.push(total);
            cotangent.push(cot);
            total += f64::from(bed.thickness_m) * cot;
        }
        run.push(total);
        let (s, c) = libm::sincosf(config.dip_azimuth_deg.to_radians());
        Self {
            rise: Vec2::new(c, s) * -libm::tanf(config.dip_deg.clamp(0.0, 80.0).to_radians()),
            period_m: f64::from(base),
            period_run: total,
            config,
            beds,
            run,
            cotangent,
            seed,
        }
    }

    #[must_use]
    pub fn beds(&self) -> &[Bed] {
        &self.beds
    }

    /// Height of the bedding datum above level at a world position.
    #[must_use]
    pub fn shift(&self, position: Vec2) -> f32 {
        let fold = if self.config.fold_amplitude_m > 0.0 {
            self.config.fold_amplitude_m
                * 1.6
                * fractal(
                    position.x,
                    position.y,
                    self.config.fold_wavelength_m,
                    3,
                    self.seed ^ 0x51F0_1D5A,
                )
        } else {
            0.0
        };
        self.rise.dot(position) + fold
    }

    fn locate(&self, stack_m: f64) -> (f64, usize, f64) {
        let cycle = (stack_m / self.period_m).floor();
        let local = stack_m - cycle * self.period_m;
        let bed = self
            .beds
            .partition_point(|b| f64::from(b.base_m) <= local)
            .saturating_sub(1);
        (cycle, bed, local)
    }

    /// Bed at a height above the bedding datum.
    #[must_use]
    pub fn bed_at(&self, stack_m: f32) -> &Bed {
        &self.beds[self.locate(f64::from(stack_m)).1]
    }

    /// Horizontal distance a wall needs to climb from the stack base to here.
    pub(crate) fn run_at(&self, stack_m: f64) -> f64 {
        let (cycle, bed, local) = self.locate(stack_m);
        cycle * self.period_run
            + self.run[bed]
            + (local - f64::from(self.beds[bed].base_m)) * self.cotangent[bed]
    }

    /// Inverse of [`Self::run_at`].
    pub(crate) fn height_after(&self, run: f64) -> f64 {
        let cycle = (run / self.period_run).floor();
        let local = run - cycle * self.period_run;
        let bed = self
            .run
            .partition_point(|&r| r <= local)
            .saturating_sub(1)
            .min(self.beds.len() - 1);
        cycle * self.period_m
            + f64::from(self.beds[bed].base_m)
            + (local - self.run[bed]) / self.cotangent[bed]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_and_height_are_inverse_and_monotone() {
        let rock = Bedrock::new(BedrockConfig::default());
        let mut last = f64::NEG_INFINITY;
        for i in -4000..4000 {
            let h = f64::from(i) * 0.37;
            let run = rock.run_at(h);
            assert!(run > last);
            last = run;
            assert!((rock.height_after(run) - h).abs() < 1e-6, "{h}");
        }
    }

    #[test]
    fn beds_are_uneven_and_follow_the_requested_dip() {
        let rock = Bedrock::new(BedrockConfig {
            dip_deg: 10.0,
            dip_azimuth_deg: 90.0,
            fold_amplitude_m: 0.0,
            ..Default::default()
        });
        let drop = rock.shift(Vec2::ZERO) - rock.shift(Vec2::new(0.0, 100.0));
        assert!((libm::atan2f(drop, 100.0).to_degrees() - 10.0).abs() < 0.01);
        assert!(rock.shift(Vec2::new(100.0, 0.0)).abs() < 1e-3);
        let thin = rock
            .beds()
            .iter()
            .map(|b| b.thickness_m)
            .fold(f32::MAX, f32::min);
        let thick = rock
            .beds()
            .iter()
            .map(|b| b.thickness_m)
            .fold(0.0, f32::max);
        assert!(thick > thin * 8.0);
    }
}
