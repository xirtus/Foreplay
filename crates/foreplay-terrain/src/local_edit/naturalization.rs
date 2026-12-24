// SPDX-License-Identifier: MPL-2.0
//! Metre-scale terrain relief resolved only at adequate sample spacing.

use std::f32::consts::TAU;

use bevy_math::Vec2;
use foreplay_ir::terrain_recipe::GroundProfile;

use crate::{
    AeolianDunesConfig, HeightField, Result,
    aeolian::simulate_dunes,
    noise::{NoiseBasis, NoiseConfig, fold_seed_u64, hash2_unit, sample_noise_2d},
};

use super::smooth_unit;

#[derive(Clone, Copy)]
pub(crate) struct GroundNaturalization {
    pub profile: GroundProfile,
    pub strength: f32,
    pub wind_direction_deg: f32,
}

pub(super) struct GroundRelief {
    rolling: NoiseConfig,
    detail: NoiseConfig,
    burrow_seed: u32,
    burrow_weight: f32,
    hydro_limit: f32,
    strength: f32,
    sand: Option<SandRelief>,
}

struct SandRelief {
    wind: Vec2,
    sand_change: Vec<f32>,
    ripple_weight: f32,
}

impl GroundRelief {
    pub(super) fn new(base: &HeightField, config: GroundNaturalization, seed: u64) -> Result<Self> {
        let (roll_wavelength, roll_height, detail_wavelength, detail_height, burrows, hydro_limit) =
            match config.profile {
                GroundProfile::Meadow => (22.0, 0.75, 6.0, 0.18, 0.8, 0.09),
                GroundProfile::Forest => (16.0, 0.64, 4.0, 0.26, 1.0, 0.08),
                GroundProfile::Desert => (36.0, 0.45, 8.0, 0.11, 0.0, 0.05),
                GroundProfile::MaintainedGrade => (28.0, 0.045, 6.0, 0.012, 0.0, 0.0),
            };
        let band = |wavelength, height, seed| NoiseConfig {
            seed,
            basis: NoiseBasis::Simplex,
            frequency: 1.0 / wavelength,
            octaves: 1,
            amplitude: height * resolved_weight(wavelength, base.cell_size),
            ..Default::default()
        };
        let sand = if config.profile == GroundProfile::Desert {
            SandRelief::simulate(base, config.wind_direction_deg, seed)?
        } else {
            None
        };
        Ok(Self {
            rolling: band(roll_wavelength, roll_height, seed ^ 0xef01_2395),
            detail: band(detail_wavelength, detail_height, seed ^ 0x721c_55ad),
            burrow_seed: fold_seed_u64(seed ^ 0x1535_8d29),
            burrow_weight: burrows * resolved_weight(0.95, base.cell_size),
            hydro_limit,
            strength: config.strength,
            sand,
        })
    }

    pub(super) fn hydro_limit(&self) -> f32 {
        self.hydro_limit
    }

    pub(super) fn delta(
        &self,
        field: &HeightField,
        x: u32,
        z: u32,
        point: Vec2,
        hydro: f32,
    ) -> f32 {
        // Roll and loose soil belong on sheltered ground. A cliff keeps its existing strata.
        let normal_y = field.normal_at_cell(x, z).y;
        let soil = smooth_unit((normal_y - 0.76) / 0.22);
        let rolling = sample_noise_2d(point, &self.rolling);
        let detail = sample_noise_2d(point, &self.detail);
        let burrow = if self.burrow_weight > 0.0 && soil > 0.0 {
            self.burrow_weight * burrow_relief(point, self.burrow_seed)
        } else {
            0.0
        };
        let sand = self.sand.as_ref().map_or(0.0, |sand| {
            let i = (z * field.width + x) as usize;
            sand.delta(i, point, rolling)
        });
        self.strength * (hydro + soil * (rolling + detail + burrow + sand))
    }
}

impl SandRelief {
    fn simulate(base: &HeightField, degrees: f32, seed: u64) -> Result<Option<Self>> {
        let dune_weight = resolved_weight(14.0, base.cell_size);
        if dune_weight == 0.0 {
            return Ok(None);
        }
        let angle = degrees.to_radians();
        let wind = Vec2::new(libm::cosf(angle), libm::sinf(angle));
        let supply = 0.36 * dune_weight;
        let initial = HeightField::from_data(
            base.width,
            base.height,
            base.bounds_min,
            base.cell_size,
            vec![supply; base.data.len()],
        )?;
        let cooked = simulate_dunes(
            base,
            Some(&initial),
            &AeolianDunesConfig {
                seed,
                iterations: 4,
                wind_dir: wind,
                sand_supply: supply,
                ..Default::default()
            },
        )?;
        let sand_change = cooked
            .sand_depth
            .data
            .into_iter()
            .map(|height| height - supply)
            .collect();
        Ok(Some(Self {
            wind,
            sand_change,
            ripple_weight: resolved_weight(3.4, base.cell_size),
        }))
    }

    fn delta(&self, i: usize, point: Vec2, warp: f32) -> f32 {
        // Short asymmetric bedforms sit on top of the transported sand field.
        let phase = (point.dot(self.wind) / 3.4 + warp * 0.8).rem_euclid(1.0);
        let ripple = libm::cosf(TAU * phase) - 0.23 * libm::sinf(2.0 * TAU * phase);
        self.sand_change[i] + self.ripple_weight * 0.12 * ripple
    }
}

fn resolved_weight(wavelength: f32, pitch: f32) -> f32 {
    // Fade a whole band before it collapses into a sawtooth at coarse resolution.
    smooth_unit((wavelength / pitch - 4.0) / 3.0)
}

fn burrow_relief(point: Vec2, seed: u32) -> f32 {
    const SPACING_M: f32 = 6.0;
    let lattice = point / SPACING_M;
    let cell = lattice.floor();
    let (x, z) = (cell.x as i32, cell.y as i32);
    if hash2_unit(x, z, seed) > 0.36 {
        return 0.0;
    }
    let center = Vec2::new(
        hash2_unit(x, z, seed ^ 0x38ef),
        hash2_unit(x, z, seed ^ 0x3c83),
    ) * 0.54
        + Vec2::splat(0.23);
    let radius = 0.46 + 0.18 * hash2_unit(x, z, seed ^ 0xaa18);
    let local = (lattice - cell - center) * (SPACING_M / radius);
    let bowl = 1.0 - smooth_unit(local.length() / 0.46);
    let spoil = 1.0 - smooth_unit((local - Vec2::new(0.50, 0.28)).length() / 0.68);
    0.18 * spoil - 0.20 * bowl
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burrows_pair_a_cut_with_displaced_soil_and_fade_out_on_coarse_ground() {
        let mut min = 0.0_f32;
        let mut max = 0.0_f32;
        for z in 0..200 {
            for x in 0..200 {
                let height = burrow_relief(Vec2::new(x as f32, z as f32) * 0.05, 47);
                min = min.min(height);
                max = max.max(height);
            }
        }
        assert!(min < -0.15 && max > 0.13, "cut {min}, spoil {max}");
        assert_eq!(resolved_weight(0.95, 1.0), 0.0);
        assert_eq!(resolved_weight(0.95, 0.125), 1.0);
    }
}
