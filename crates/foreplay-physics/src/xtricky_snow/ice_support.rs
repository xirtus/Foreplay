// SPDX-License-Identifier: MPL-2.0

use foreplay_core::causal_field::{
    ActiveTier, DIRTY_MECH, FieldCellCoord, GaussianKernel3, ResponseEnv, ResponsePalette,
    WorldField,
};

/// Authored ice geometry owned by a specific surface layer of the field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IceSupportCell {
    pub coord: FieldCellCoord,
    pub thickness_m: f32,
    pub unsupported_span_m: f32,
}

/// A calibrated game-material approximation for a load on a floating or unsupported lid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IceSupportMaterial {
    pub flexural_strength_pa: f32,
    pub release_temperature_c: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IceSupportResult {
    pub capacity_n: f32,
    pub carries_load: bool,
    pub failed_this_load: bool,
    pub damage_events: usize,
}

impl IceSupportMaterial {
    /// Read the strength of the lid for a given footprint. Damage uses the cell's
    /// mechanical damage lane, so the caller must resolve ice-layer ownership first.
    #[must_use]
    pub fn support_capacity_n(
        self,
        layer: IceSupportCell,
        area_m2: f32,
        field: &WorldField,
        palette: &ResponsePalette,
        env: &ResponseEnv,
    ) -> Option<f32> {
        if !self.flexural_strength_pa.is_finite()
            || self.flexural_strength_pa <= 0.0
            || !self.release_temperature_c.is_finite()
            || !layer.thickness_m.is_finite()
            || layer.thickness_m <= 0.0
            || !layer.unsupported_span_m.is_finite()
            || layer.unsupported_span_m < 0.0
            || !area_m2.is_finite()
            || area_m2 <= 0.0
        {
            return None;
        }
        let cell = field.get_cell(layer.coord)?;
        let temperature = cell.temperature_c();
        if !temperature.is_finite() {
            return None;
        }
        if temperature > self.release_temperature_c {
            return Some(0.0);
        }
        let damage = cell.strain_or_damage().clamp(0.0, 1.0);
        let footprint_radius = (f64::from(area_m2) / std::f64::consts::PI).sqrt();
        let span_factor = 1.0 + f64::from(layer.unsupported_span_m) / footprint_radius;
        let flexural_capacity = f64::from(self.flexural_strength_pa)
            * f64::from(layer.thickness_m).powi(2)
            / span_factor;
        let bearing = palette
            .get(cell.response_palette_id())
            .evaluate(cell, env)
            .bearing_strength_pa;
        let capacity = flexural_capacity.min(f64::from(bearing) * f64::from(area_m2))
            * f64::from(1.0 - damage);
        (capacity.is_finite() && capacity >= 0.0)
            .then_some(capacity.min(f64::from(f32::MAX)) as f32)
    }

    /// Apply a resolved load to a layer, committing a persistent opening and a bounded
    /// surrounding damage footprint when its capacity is exceeded.
    ///
    /// Supply neighboring cells from the same ice layer only. Solid support and water
    /// forces are resolved by the caller using the returned support result.
    #[must_use]
    pub fn apply_load(
        self,
        layer: IceSupportCell,
        area_m2: f32,
        load_n: f32,
        damage_envelope: GaussianKernel3,
        neighbors: &[FieldCellCoord],
        field: &mut WorldField,
        palette: &ResponsePalette,
        env: &ResponseEnv,
    ) -> Option<IceSupportResult> {
        if !load_n.is_finite() || load_n < 0.0 {
            return None;
        }
        let capacity_n = self.support_capacity_n(layer, area_m2, field, palette, env)?;
        let mut result = IceSupportResult {
            capacity_n,
            carries_load: capacity_n > 0.0 && load_n <= capacity_n,
            failed_this_load: load_n > capacity_n && capacity_n > 0.0,
            damage_events: 0,
        };
        if !result.failed_this_load {
            return Some(result);
        }

        let mut affected = neighbors.to_vec();
        affected.push(layer.coord);
        affected.sort_unstable();
        affected.dedup();
        for coord in affected {
            let Some(mut cell) = field.get_cell(coord).copied() else {
                continue;
            };
            let damage = if coord == layer.coord {
                1.0
            } else {
                let Some((weight, _)) =
                    damage_envelope.value_and_gradient(field.cell_center(coord))
                else {
                    continue;
                };
                (0.5 * weight) as f32
            };
            let previous = cell.strain_or_damage();
            if damage <= previous {
                continue;
            }
            cell.set_strain_or_damage(damage);
            if cell.strain_or_damage() <= previous {
                continue;
            }
            if result.damage_events == 0 {
                field.epoch = field.epoch.wrapping_add(1);
            }
            cell.set_active_tier(cell.active_tier().max(ActiveTier::Hz15));
            cell.mark_dirty(DIRTY_MECH, field.epoch);
            field.set_cell(coord, cell);
            result.damage_events += 1;
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Quat, Vec3};
    use foreplay_core::causal_field::{ResponseCardId, WorldFieldCell32};

    #[test]
    fn causal_ice_holds_a_walker_then_fails_under_a_heavier_load() {
        let coord = FieldCellCoord::default();
        let neighbor = FieldCellCoord { x: 1, ..coord };
        let far = FieldCellCoord { x: 8, ..coord };
        let deck = FieldCellCoord { y: 1, ..coord };
        let mut field = WorldField::new(0.5);
        let ice = WorldFieldCell32::with_card(ResponseCardId::Granite, -4.0);
        for cell in [coord, neighbor, far, deck] {
            field.set_cell(cell, ice);
        }
        let envelope =
            GaussianKernel3::new(field.cell_center(coord), Vec3::splat(0.5), Quat::IDENTITY)
                .unwrap();
        let material = IceSupportMaterial {
            flexural_strength_pa: 3_000_000.0,
            release_temperature_c: 0.0,
        };
        let layer = IceSupportCell {
            coord,
            thickness_m: 0.07,
            unsupported_span_m: 1.2,
        };
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let before = field.digest_fnv1a();
        let mut replica = field.clone();
        let walk = material
            .apply_load(
                layer,
                0.05,
                800.0,
                envelope,
                &[neighbor, far],
                &mut field,
                &palette,
                &env,
            )
            .unwrap();
        assert!(walk.carries_load);
        assert_eq!(field.digest_fnv1a(), before);
        let ride = material
            .apply_load(
                layer,
                0.26,
                4000.0,
                envelope,
                &[far, neighbor, neighbor],
                &mut field,
                &palette,
                &env,
            )
            .unwrap();
        assert!(ride.failed_this_load && !ride.carries_load);
        assert_eq!(ride.damage_events, 2);
        assert_eq!(field.get_cell(far), Some(&ice));
        assert_eq!(field.get_cell(deck), Some(&ice));
        let changes = field.extract_delta_since(replica.epoch);
        assert_eq!(changes.entries.len(), 2);
        replica.apply_delta(&changes).unwrap();
        assert_eq!(field.digest_fnv1a(), replica.digest_fnv1a());
        assert_eq!(
            material.support_capacity_n(layer, 0.05, &replica, &palette, &env),
            Some(0.0)
        );
        let again = material
            .apply_load(
                layer,
                0.05,
                800.0,
                envelope,
                &[neighbor, far],
                &mut field,
                &palette,
                &env,
            )
            .unwrap();
        assert!(!again.carries_load && !again.failed_this_load && again.damage_events == 0);
        assert_eq!(field.digest_fnv1a(), replica.digest_fnv1a());
    }
}
