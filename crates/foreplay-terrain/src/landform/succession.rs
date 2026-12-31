// SPDX-License-Identifier: MPL-2.0
//! Long-term ground changes. Keep one serializable history per map and update
//! it at weather events or day boundaries, outside the render loop. WorldField
//! and ContactTrail are read-only inputs. The fine rut and residue stay in the
//! trail, so rendering them over the changed map never charges the cut twice.
//!
//! Save [`Succession`] along with the matching map. Call
//! [`GameMap::advance_succession`] once per storm, then use zero weather
//! iterations for recovery between storms. Runoff and the causal field can
//! temporarily darken the surface. As grass returns, color approaches the
//! original painted ground. Initial exposure is estimated from the map's
//! weathering mask, with a fully weathered site representing one year.
//!
//! ```no_run
//! use foreplay_core::causal_field::WorldField;
//! use foreplay_terrain::{LivingWeatheringConfig, contact_trail::ContactTrail,
//!     landform::{MapConfig, succession::SuccessionStep}};
//! let mut map = MapConfig::default().grow()?;
//! let mut history = map.succession();
//! let field = WorldField::new(0.5);
//! let trail = ContactTrail::new(Default::default())?;
//! let storm = SuccessionStep { days: 3.0, seed: 44, weather: LivingWeatheringConfig::default() };
//! let change = map.advance_succession(&mut history, &field, &trail, 1, &storm)?;
//! assert!(change.eroded_m3 >= 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use super::GameMap;
use crate::{
    LivingWeatheringConfig, Result, RoadsideField, TerrainError, contact_trail::ContactTrail,
    erosion::apply_living_weathering,
};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::WorldField;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SuccessionStep {
    /// Days of biological recovery since the last update.
    pub days: f32,
    pub seed: u64,
    /// One weather event per call. Set iterations to zero between storms.
    pub weather: LivingWeatheringConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Site {
    age: f32,
    pressure: f32,
    grass: f32,
    trees: f32,
    moisture: f32,
    albedo: Vec3,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Succession {
    origin: Vec2,
    pitch: f32,
    width: u32,
    sites: Vec<Site>,
}

impl Succession {
    /// Effective exposure age, in days. A fresh cut exposes younger material.
    pub fn age_days(&self, x: u32, z: u32) -> Option<f32> {
        if x >= self.width {
            return None;
        }
        self.sites
            .get((u64::from(z) * u64::from(self.width) + u64::from(x)) as usize)
            .map(|s| s.age)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize)]
pub struct SuccessionReport {
    pub disturbed_cells: usize,
    pub protected_cells: usize,
    pub eroded_m3: f64,
    pub deposited_m3: f64,
    pub grass_delta_m2: f64,
}

impl GameMap {
    /// Remember the site's ecological carrying capacity before traffic.
    pub fn succession(&self) -> Succession {
        let h = self.height_field();
        let g = &self.ground;
        let sites = g
            .albedo
            .iter()
            .enumerate()
            .map(|(i, &albedo)| {
                let (x, z) = (i as u32 % h.width, i as u32 / h.width);
                Site {
                    age: 365.0 * g.weathering.get_f32(x, z),
                    pressure: 0.0,
                    grass: g.grass.get_f32(x, z),
                    trees: g.trees.get_f32(x, z),
                    moisture: g.moisture.get_f32(x, z),
                    albedo,
                }
            })
            .collect();
        Succession {
            origin: h.bounds_min,
            pitch: h.cell_size,
            width: h.width,
            sites,
        }
    }

    /// Apply one coarse weather event and regrow vegetation in place. Road
    /// crowns are always protected, regardless of the weather preset.
    pub fn advance_succession(
        &mut self,
        history: &mut Succession,
        field: &WorldField,
        trail: &ContactTrail,
        support_id: u64,
        step: &SuccessionStep,
    ) -> Result<SuccessionReport> {
        let h = self.height_field();
        let weather = step.weather;
        if history.width != h.width
            || history.sites.len() != h.data.len()
            || history.origin != h.bounds_min
            || history.pitch != h.cell_size
            || !step.days.is_finite()
            || step.days < 0.0
            || !weather.rain_intensity.is_finite()
            || !weather.cut_erodibility.is_finite()
            || !weather.shoulder_erodibility.is_finite()
        {
            return Err(TerrainError::InvalidParameter(
                "succession needs matching grid, nonnegative time and finite weather".into(),
            ));
        }
        let (w, rows, pitch) = (h.width, h.height, h.cell_size);
        let mut roadside = RoadsideField::new(w, rows)?;
        let mut pressure = vec![0.0f32; h.data.len()];
        let trail_fraction = (trail.config().cell_size_m / pitch).powi(2).min(1.0);
        let field_fraction = (field.cell_size_m / pitch).powi(2).min(1.0);
        // Rasterize sparse cells onto their nearest grid point. Sampling only
        // at grid points loses whole footprints between one-meter vertices.
        for (xz, s) in trail.cells(support_id) {
            let p = ((Vec2::from(xz) - h.bounds_min) / pitch).round();
            if p.x < 0.0 || p.y < 0.0 || p.x >= w as f32 || p.y >= rows as f32 {
                continue;
            }
            let i = p.y as usize * w as usize + p.x as usize;
            let load = (s.compaction + 0.5 * s.shear).clamp(0.0, 1.0);
            // A boot must not flatten an entire two-meter patch of grass.
            pressure[i] = (pressure[i] + load * trail_fraction).min(1.0);
            roadside.cells[i].moisture = roadside.cells[i]
                .moisture
                .max((s.water_depth_m / 0.01).min(1.0));
        }
        for (i, cell) in roadside.cells.iter_mut().enumerate() {
            let (x, z) = (i as u32 % w, i as u32 / w);
            let pos = h.cell_world_pos(x, z);
            let coord = field.world_to_cell(Vec3::new(pos.x, h.data[i], pos.y));
            let mut damp = history.sites[i].moisture;
            if let Some(local) = field.get_cell(coord) {
                damp = local.moisture();
                pressure[i] = pressure[i].max(local.compaction() * field_fraction);
            }
            cell.moisture = cell.moisture.max(damp);
            let road = self.land.footprint.get_f32(x, z);
            let path = self.land.trodden.get_f32(x, z);
            cell.zone_blend = if road >= 0.8 {
                0.0
            } else if road > 0.0 || path >= 0.4 || pressure[i] >= 0.55 {
                0.3
            } else if self.land.washed.get_f32(x, z) > 0.1 {
                0.6
            } else {
                1.0
            };
        }
        let event = apply_living_weathering(
            h,
            &roadside,
            &LivingWeatheringConfig {
                road_erodibility: 0.0,
                ..weather
            },
            step.seed,
        )?;
        let mut report = SuccessionReport::default();
        let area = f64::from(pitch).powi(2);
        let ground = &mut self.ground;
        let land = &mut self.land.land;
        for (i, site) in history.sites.iter_mut().enumerate() {
            let cell = &roadside.cells[i];
            if cell.zone_blend < 0.2 {
                report.protected_cells += 1;
                continue;
            }
            let (x, z) = (i as u32 % w, i as u32 / w);
            let delta = event.height.data[i] - land.height.data[i];
            if delta != 0.0 {
                // Loose debris moves first. Soil belongs to the firm surface,
                // and fill is already included in the debris layer.
                let loose = land.scree_m.get_f32(x, z);
                let remaining = (loose + delta).max(0.0);
                let firm_loss = (-delta - loose).max(0.0);
                land.height.data[i] = event.height.data[i];
                land.rock.data[i] -= firm_loss;
                land.scree_m.set_f32(x, z, remaining);
                let fill = self.land.fill_m.get_f32(x, z);
                self.land.fill_m.set_f32(x, z, fill.min(remaining));
                let soil = land.soil_m.get_f32(x, z);
                land.soil_m.set_f32(x, z, (soil - firm_loss).max(0.0));
                report.eroded_m3 += f64::from((-delta).max(0.0)) * area;
                report.deposited_m3 += f64::from(delta.max(0.0)) * area;
            }
            // A persistent mark is one disturbance. Only additional loading
            // can reset the clock again.
            let strike = (pressure[i] - site.pressure).max(0.0);
            site.pressure = pressure[i];
            let disturbance = strike.max((delta.abs() / 0.04).min(1.0));
            report.disturbed_cells += usize::from(disturbance > 0.0);
            site.age = (site.age + step.days).min(36500.0) * (1.0 - disturbance);
            let weathered = (site.age / 365.0).min(1.0);
            // Use the same weathering coefficient as the ground painter,
            // applying only its change since the previous event.
            let rough = ground.roughness.get_f32(x, z)
                + 0.07 * (ground.weathering.get_f32(x, z) - weathered);
            ground.roughness.set_f32(x, z, rough.clamp(0.0, 1.0));
            ground.weathering.set_f32(x, z, weathered);
            let damp = (cell.moisture + 0.22 * event.runoff_mask.get_f32(x, z)).clamp(0.0, 1.0);
            ground.moisture.set_f32(x, z, damp);
            let growth = step.days
                * (0.12 + 0.88 * damp)
                * (1.0 - 0.75 * pressure[i])
                * (1.0 - ground.snow.get_f32(x, z));
            let recover = |old: f32, capacity: f32, days: f32| {
                let healed = capacity + (old - capacity) * (-growth / days).exp();
                (healed * (1.0 - disturbance)).clamp(0.0, 1.0)
            };
            let old = ground.grass.get_f32(x, z);
            let grass = recover(old, site.grass, 14.0);
            let trees = recover(ground.trees.get_f32(x, z), site.trees, 730.0);
            ground.grass.set_f32(x, z, grass);
            ground.trees.set_f32(x, z, trees);
            report.grass_delta_m2 += f64::from(grass - old) * area;
            let bare = (site.grass - grass).max(0.0);
            let earth = Vec3::new(0.19, 0.115, 0.065) * (1.0 - 0.22 * weathered);
            ground.albedo[i] =
                site.albedo.lerp(earth, bare) * (1.0 - 0.25 * (damp - site.moisture));
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        contact_trail::{ContactKind, ContactStamp, TrailMaterial},
        landform::MapConfig,
    };
    use foreplay_core::causal_field::{ResponseCardId, WorldFieldCell32};

    fn place() -> GameMap {
        MapConfig {
            size_m: 62.0,
            cells: 32,
            roads: 0,
            ..Default::default()
        }
        .grow()
        .unwrap()
    }

    #[test]
    fn invalid_time_does_not_partial_commit_a_storm() {
        let mut map = place();
        let mut history = map.succession();
        let original = (map.clone(), history.clone());
        let step = SuccessionStep {
            days: -1.0,
            seed: 1,
            weather: Default::default(),
        };
        let result = map.advance_succession(
            &mut history,
            &WorldField::default(),
            &ContactTrail::new(Default::default()).unwrap(),
            2,
            &step,
        );
        assert!(result.is_err());
        assert_eq!((map, history), original);
    }

    #[test]
    fn storm_moves_one_layer_at_a_time_and_spares_the_crown() {
        let mut map = place();
        for x in 0..32 {
            map.land.footprint.set_f32(x, 16, 1.0);
        }
        let before = map.clone();
        let mut history = map.succession();
        let step = SuccessionStep {
            days: 2.0,
            seed: 17,
            weather: LivingWeatheringConfig {
                road_erodibility: 1.0,
                ..Default::default()
            },
        };
        let report = map
            .advance_succession(
                &mut history,
                &WorldField::new(0.5),
                &ContactTrail::new(Default::default()).unwrap(),
                4,
                &step,
            )
            .unwrap();
        assert!(
            report.protected_cells >= 32 && report.eroded_m3 > 0.0 && report.deposited_m3 > 0.0
        );
        for x in 0..32 {
            assert_eq!(
                map.height_field().get(x, 16),
                before.height_field().get(x, 16)
            );
            assert_eq!(
                map.ground.grass.get_f32(x, 16),
                before.ground.grass.get_f32(x, 16)
            );
            for z in 0..32 {
                let a = &map.land.land;
                let b = &before.land.land;
                let dz = a.height.get(x, z).unwrap() - b.height.get(x, z).unwrap();
                let layers = a.rock.get(x, z).unwrap() - b.rock.get(x, z).unwrap()
                    + a.scree_m.get_f32(x, z)
                    - b.scree_m.get_f32(x, z);
                assert!((dz - layers).abs() < 1e-5);
                assert!(a.soil_m.get_f32(x, z) >= 0.0);
            }
        }
    }

    #[test]
    fn between_storms_a_single_pressure_event_recovers_without_recutting_ground() {
        let mut map = place();
        let (x, z) = (11, 8);
        let p = map.height_field().cell_world_pos(x, z);
        let shoe = (p + Vec2::splat(0.38)).to_array();
        let mut trail = ContactTrail::new(Default::default()).unwrap();
        trail
            .apply_stamp(ContactStamp {
                support_id: 4,
                start_xz_m: shoe,
                end_xz_m: shoe,
                direction_xz: [1.0, 0.0],
                half_length_m: 0.15,
                half_width_m: 0.06,
                load_n: 900.0,
                slip_work_j: 6.0,
                kind: ContactKind::Boot,
                material: TrailMaterial::Mud,
                wetness: 0.5,
            })
            .unwrap();
        let mut field = WorldField::new(0.5);
        let mut wet = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 12.0);
        wet.set_moisture(0.94);
        wet.set_compaction(0.0);
        field.set_cell(
            field.world_to_cell(Vec3::new(p.x, map.height_field().get(x, z).unwrap(), p.y)),
            wet,
        );
        map.ground.grass.set_f32(x, z, 0.8);
        map.ground.trees.set_f32(x, z, 0.6);
        map.ground.snow.set_f32(x, z, 0.0);
        map.land.footprint.set_f32(x, z, 0.0);
        let before = map.land.clone();
        let mut history = map.succession();
        let mut step = SuccessionStep {
            days: 1.0,
            seed: 4,
            weather: LivingWeatheringConfig {
                iterations: 0,
                ..Default::default()
            },
        };
        let first = map
            .advance_succession(&mut history, &field, &trail, 4, &step)
            .unwrap();
        assert_eq!(first.disturbed_cells, 1);
        assert!(first.grass_delta_m2 < 0.0 && first.grass_delta_m2 > -0.06);
        assert!(map.ground.moisture.get_f32(x, z) > 0.93);
        let damaged = map.ground.grass.get_f32(x, z);
        assert!(damaged < 0.8);
        let age = history.age_days(x, z).unwrap();
        let mut resumed: Succession =
            serde_json::from_slice(&serde_json::to_vec(&history).unwrap()).unwrap();
        assert_eq!(resumed, history);
        step.days = 80.0;
        let second = map
            .advance_succession(&mut resumed, &field, &trail, 4, &step)
            .unwrap();
        assert_eq!(second.disturbed_cells, 0);
        assert!(map.ground.grass.get_f32(x, z) > damaged);
        assert!((resumed.age_days(x, z).unwrap() - age - 80.0).abs() < 1e-4);
        assert_eq!(map.land, before);
    }
}
