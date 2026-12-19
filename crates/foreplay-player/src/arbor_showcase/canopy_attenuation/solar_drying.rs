// SPDX-License-Identifier: MPL-2.0

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    DIRTY_HYDRO, FieldCellCoord, ResponseEnv, ResponsePalette, WorldField, f16_bits_to_f32,
    f32_to_f16_bits,
};

use super::GaussianCanopyField;

/// Latent heat per cubic meter of liquid water near ambient temperature (J/m³).
const WATER_VAPORIZATION_J_M3: f64 = 2.45e9;
const MAX_EXPOSURE_RECEIVERS: usize = 512;

/// World-space solar source for a fixed drying tick. The ray length needs to reach above the
/// selected canopy. The normal irradiance is measured before receiving-surface tilt and shade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopySolarFrame {
    pub direction_to_sun: Vec3,
    pub direct_normal_irradiance_w_m2: f64,
    pub sun_segment_length_m: f32,
    pub year_phase: f32,
}

/// One populated field cell on the caller's chosen surface layer, with an optic calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopySolarReceiver {
    pub cell: FieldCellCoord,
    pub surface_normal: Vec3,
    pub dry_albedo: f32,
}

/// Camera-independent direct sunlight and actual evaporation from the stored film.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopySolarExposureReceipt {
    pub cell: FieldCellCoord,
    pub canopy_transmittance: f64,
    pub absorbed_irradiance_w_m2: f64,
    pub evaporation_budget_m3: f64,
    pub evaporated_m3: f64,
}

/// Opt-in fixed-interval adapter for film evaporation over a selected watershed receiver layer.
/// Keep this clock with the owning simulation's scratch/replay state. The adapter accounts only
/// for light-driven film evaporation; convection, phase changes, and pore moisture remain with
/// the existing WorldField updates. Use one instance for the owned surface receivers.
#[derive(Clone, Debug)]
pub struct CanopySolarDrying {
    interval_s: f64,
    evaporation_efficiency: f64,
    last_tick: Option<u64>,
}

impl CanopySolarDrying {
    /// Select an experimental interval of up to one minute and a fraction of absorbed energy for
    /// evaporation. Use an interval appropriate for the binary16 film depth resolution.
    #[must_use]
    pub fn new(interval_s: f64, evaporation_efficiency: f64) -> Option<Self> {
        if !(0.0 < interval_s && interval_s <= 60.0)
            || !(0.0..=1.0).contains(&evaporation_efficiency)
        {
            return None;
        }
        Some(Self {
            interval_s,
            evaporation_efficiency,
            last_tick: None,
        })
    }

    /// Apply one tick in stable cell order. `None` indicates invalid, duplicate, missing or stale
    /// input and leaves the field and clock intact. Each voxel represents a cell-sized surface
    /// receiver area. A quantized depth change can only spend the current tick's energy budget.
    /// A changed batch advances the field epoch once for strict incremental replication.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_tick(
        &mut self,
        tick: u64,
        canopy: &GaussianCanopyField,
        field: &mut WorldField,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        sunlight: CanopySolarFrame,
        receivers: &[CanopySolarReceiver],
    ) -> Option<Vec<CanopySolarExposureReceipt>> {
        let sun = sunlight.direction_to_sun.try_normalize()?;
        if self.last_tick.is_some_and(|previous| tick <= previous)
            || receivers.len() > MAX_EXPOSURE_RECEIVERS
            || !sunlight.direct_normal_irradiance_w_m2.is_finite()
            || sunlight.direct_normal_irradiance_w_m2 < 0.0
            || !sunlight.sun_segment_length_m.is_finite()
            || sunlight.sun_segment_length_m <= 0.0
            || !sunlight.year_phase.is_finite()
            || !field.cell_size_m.is_finite()
            || field.cell_size_m <= 0.0
        {
            return None;
        }

        let mut order: Vec<_> = receivers.iter().collect();
        order.sort_unstable_by_key(|receiver| receiver.cell);
        if order.windows(2).any(|pair| pair[0].cell == pair[1].cell) {
            return None;
        }
        let area_m2 = f64::from(field.cell_size_m).powi(2);
        let mut staged = Vec::with_capacity(order.len());
        for receiver in order {
            let mut cell = *field.get_cell(receiver.cell)?;
            let normal = receiver.surface_normal.try_normalize()?;
            if !(0.0..=1.0).contains(&receiver.dry_albedo) {
                return None;
            }
            let start = field.cell_center(receiver.cell);
            let end = start + sun * sunlight.sun_segment_length_m;
            let transmittance = canopy
                .sample_segment(start, end, sunlight.year_phase)?
                .transmittance;
            let incident = sunlight.direct_normal_irradiance_w_m2
                * f64::from(normal.dot(sun).max(0.0))
                * f64::from(u8::from(sun.y > 0.0))
                * transmittance;
            let response = palette.get(cell.response_palette_id()).evaluate(&cell, env);
            let absorbed = incident
                * (1.0
                    - f64::from((receiver.dry_albedo * response.porosity_darken).clamp(0.0, 1.0)));
            let before = f64::from(cell.water_depth_m());
            if !absorbed.is_finite() || !before.is_finite() || before < 0.0 {
                return None;
            }
            let potential_depth = if cell.temperature_c() > 0.0 {
                (absorbed * self.interval_s * self.evaporation_efficiency / WATER_VAPORIZATION_J_M3)
                    .min(before)
            } else {
                0.0
            };

            let target = before - potential_depth;
            let mut bits = f32_to_f16_bits(target as f32);
            // Round the remaining film upwards so the encoded removal never exceeds the budget.
            if f64::from(f16_bits_to_f32(bits)) < target {
                bits += 1;
            }
            let next = f16_bits_to_f32(bits);
            let evaporated_m3 = (before - f64::from(next)) * area_m2;
            let update = (evaporated_m3 > 0.0).then(|| {
                cell.set_water_depth_m(next);
                cell
            });
            let receipt = CanopySolarExposureReceipt {
                cell: receiver.cell,
                canopy_transmittance: transmittance,
                absorbed_irradiance_w_m2: absorbed,
                evaporation_budget_m3: potential_depth * area_m2,
                evaporated_m3,
            };
            staged.push((update, receipt));
        }

        self.last_tick = Some(tick);
        if staged.iter().any(|(update, _)| update.is_some()) {
            field.epoch = field.epoch.wrapping_add(1);
        }
        Some(
            staged
                .into_iter()
                .map(|(update, receipt)| {
                    if let Some(mut cell) = update {
                        cell.mark_dirty(DIRTY_HYDRO, field.epoch);
                        field.set_cell(receipt.cell, cell);
                    }
                    receipt
                })
                .collect(),
        )
    }
}
