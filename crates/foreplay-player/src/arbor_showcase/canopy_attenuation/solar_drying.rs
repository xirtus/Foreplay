// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;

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
    subquantum_depth_m: Option<BTreeMap<FieldCellCoord, f64>>,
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
            subquantum_depth_m: None,
        })
    }

    /// Carry only the part of a tick's evaporation budget that cannot yet be
    /// represented by the film storage. Dry or frozen receivers drop the credit.
    #[must_use]
    pub fn with_subquantum_carry(mut self) -> Self {
        self.subquantum_depth_m = Some(BTreeMap::new());
        self
    }

    /// Apply one tick in stable cell order. `None` indicates invalid, duplicate, missing or stale
    /// input and leaves the field and clock intact. Each voxel represents a cell-sized surface
    /// receiver area. Quantized depth changes spend the current tick's budget and any
    /// subquantum remainder explicitly carried by this adapter.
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
        self.apply_tick_with_skylight(tick, canopy, field, palette, env, sunlight, 0.0, receivers)
    }

    /// Include authored diffuse horizontal irradiance from an isotropic sky.
    /// The projected sky view varies with normal tilt, with an upward canopy
    /// column as the bounded diffuse attenuation proxy.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_tick_with_skylight(
        &mut self,
        tick: u64,
        canopy: &GaussianCanopyField,
        field: &mut WorldField,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        sunlight: CanopySolarFrame,
        diffuse_horizontal_w_m2: f64,
        receivers: &[CanopySolarReceiver],
    ) -> Option<Vec<CanopySolarExposureReceipt>> {
        let sun = sunlight.direction_to_sun.try_normalize()?;
        if self.last_tick.is_some_and(|previous| tick <= previous)
            || receivers.len() > MAX_EXPOSURE_RECEIVERS
            || !sunlight.direct_normal_irradiance_w_m2.is_finite()
            || sunlight.direct_normal_irradiance_w_m2 < 0.0
            || !diffuse_horizontal_w_m2.is_finite()
            || diffuse_horizontal_w_m2 < 0.0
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
            let direct_transmittance = canopy
                .sample_segment(start, end, sunlight.year_phase)?
                .transmittance;
            let direct = sunlight.direct_normal_irradiance_w_m2
                * f64::from(normal.dot(sun).max(0.0))
                * f64::from(u8::from(sun.y > 0.0));
            let diffuse = diffuse_horizontal_w_m2 * 0.5 * f64::from(1.0 + normal.y);
            let sky_transmittance = if diffuse > 0.0 {
                canopy
                    .sample_segment(
                        start,
                        start + Vec3::Y * sunlight.sun_segment_length_m,
                        sunlight.year_phase,
                    )?
                    .transmittance
            } else {
                1.0
            };
            let incident = direct * direct_transmittance + diffuse * sky_transmittance;
            let transmittance = if diffuse > 0.0 {
                incident / (direct + diffuse)
            } else {
                direct_transmittance
            };
            let response = palette.get(cell.response_palette_id()).evaluate(&cell, env);
            let absorbed = incident
                * (1.0
                    - f64::from((receiver.dry_albedo * response.porosity_darken).clamp(0.0, 1.0)));
            let before = f64::from(cell.water_depth_m());
            if !absorbed.is_finite() || !before.is_finite() || before < 0.0 {
                return None;
            }
            let potential_depth = if cell.temperature_c() > 0.0 && before > 0.0 {
                let carry = self
                    .subquantum_depth_m
                    .as_ref()
                    .and_then(|credits| credits.get(&receiver.cell))
                    .copied()
                    .unwrap_or(0.0);
                (carry
                    + absorbed * self.interval_s * self.evaporation_efficiency
                        / WATER_VAPORIZATION_J_M3)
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
            let pending_m = (potential_depth - (before - f64::from(next))).max(0.0);
            staged.push((update, receipt, pending_m));
        }

        self.last_tick = Some(tick);
        if staged.iter().any(|(update, _, _)| update.is_some()) {
            field.epoch = field.epoch.wrapping_add(1);
        }
        if let Some(credits) = &mut self.subquantum_depth_m {
            // Only the latest owned set can retain a credit across the next tick.
            credits.clear();
            credits.extend(staged.iter().filter_map(|(_, receipt, pending_m)| {
                (*pending_m > 0.0).then_some((receipt.cell, *pending_m))
            }));
        }
        Some(
            staged
                .into_iter()
                .map(|(update, receipt, _)| {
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
