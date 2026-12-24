// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeSet;

use bevy_math::Vec3;
use foreplay_core::causal_field::{FieldCellCoord, ResponseEnv, ResponsePalette, WorldField};
use foreplay_gameplay::surface::{FieldState, Material, field_state_to_world_cell};
use foreplay_gameplay::{Surface, WorldQuery};

use super::{MstMapId, OxideCollisionWorld, PlacedStructure, avatar, mrsdaisy_road};

const ROAD_CLIMATE_RADIUS_M: f32 = 5.0;
const EXPOSED_TERRAIN_TOLERANCE_M: f32 = 0.04;

/// Fixed set of authored pavement candidates around the Timber Camp garage.
/// The Garage field remains the sole owner of their weather and tire feedback.
#[derive(Debug, Default)]
pub(super) struct RoadClimate {
    terrain: Vec<(FieldCellCoord, Vec3)>,
    owned: BTreeSet<FieldCellCoord>,
}

impl RoadClimate {
    pub(super) fn has_receivers(&self) -> bool {
        !self.terrain.is_empty()
    }

    pub(super) fn new(collider: &OxideCollisionWorld, field: &WorldField) -> Self {
        let Some((origin, _)) = mrsdaisy_road::garage_spawn(collider) else {
            return Self::default();
        };
        let radius = Vec3::splat(ROAD_CLIMATE_RADIUS_M);
        let low = field.world_to_cell(origin - radius);
        let high = field.world_to_cell(origin + radius);
        let mut terrain = Vec::new();
        for x in low.x..=high.x {
            for z in low.z..=high.z {
                let point = field.cell_center(FieldCellCoord { x, y: 0, z });
                if (point - origin).with_y(0.0).length_squared() > ROAD_CLIMATE_RADIUS_M.powi(2)
                    || mrsdaisy_road::surface_at(collider, point.x, point.z)
                        != Some(Surface::Asphalt)
                {
                    continue;
                }
                let Some(y) = collider.heightfield.sample_height(point.x, point.z) else {
                    continue;
                };
                if y <= collider.water_level_y
                    || collider
                        .ground_height_at(point.x, point.z, f32::MAX, y)
                        .is_none_or(|top| top > y + EXPOSED_TERRAIN_TOLERANCE_M)
                {
                    continue;
                }
                let surface = point.with_y(y);
                terrain.push((field.world_to_cell(surface), surface));
            }
        }
        Self {
            terrain,
            owned: BTreeSet::new(),
        }
    }

    pub(super) fn step(
        &mut self,
        dt: f32,
        field: &mut WorldField,
        palette: &ResponsePalette,
        weather: &ResponseEnv,
        collision: &OxideCollisionWorld,
        structures: &[PlacedStructure],
    ) {
        let world = avatar::World {
            collision,
            pieces: structures,
            map: MstMapId::MstProIsland,
            reference_y: 0.0,
        };
        let mut pavement = field_state_to_world_cell(&FieldState::of(Material::Asphalt));
        pavement.set_temperature_c(weather.ambient_temp_c);
        let mut exposed = BTreeSet::new();
        for &(coord, point) in &self.terrain {
            // Static owners were resolved when mounting the stencil. Recheck roofs
            // and platforms added by players before accepting precipitation.
            if !structures.is_empty()
                && world.ground_below(point.with_y(f32::MAX))
                    > point.y + EXPOSED_TERRAIN_TOLERANCE_M
            {
                continue;
            }
            if !self.owned.contains(&coord) {
                // An occupied coordinate can belong to a different field source.
                // Only this road stencil can establish a pavement-weather owner.
                if field.get_cell(coord).is_some() {
                    continue;
                }
                field.set_cell(coord, pavement);
                self.owned.insert(coord);
            }
            exposed.insert(coord);
        }
        field.step_owned_surface(dt, palette, weather, &exposed);
    }

    #[cfg(test)]
    pub(super) fn receivers(&self) -> impl Iterator<Item = FieldCellCoord> + '_ {
        self.terrain.iter().map(|&(coord, _)| coord)
    }
}
