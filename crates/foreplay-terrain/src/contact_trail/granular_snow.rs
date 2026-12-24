// SPDX-License-Identifier: MPL-2.0
//! A bounded contact-scale snow approximation. A sparse terrain owns the
//! persistent cut; the regional snowpack owns its mass and state.
//!
//! The local profile varies yielding under the sole, weights the displaced
//! rim by grade and motion, then relaxes freshly added rim material against
//! its neighbors. This is an original heightfield approximation motivated by
//! the compression and breakage behavior described in Stomakhin et al.,
//! "A Material Point Method for Snow Simulation" (SIGGRAPH 2013).

use super::{
    ContactKind, ContactStamp, Footprint, HEIGHT_UNITS_M, RIM_LIMIT, StampCell, TrailError,
};
use bevy_math::Vec2;

/// Regional snow response sampled at the contact. The first field is the
/// maximum residual cut after unloading, in meters. The terrain grade points
/// downhill, with a magnitude equal to vertical fall per horizontal meter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GranularSnowContact {
    pub cut_depth_m: f32,
    pub downslope_xz: [f32; 2],
    pub compaction: f32,
    pub cohesion: f32,
    pub crust_failed: bool,
}

impl GranularSnowContact {
    pub(super) fn validate(self) -> Result<(), TrailError> {
        if !self.cut_depth_m.is_finite()
            || self.cut_depth_m < 0.0
            || !Vec2::from_array(self.downslope_xz).is_finite()
            || !(0.0..=1.0).contains(&self.compaction)
            || !(0.0..=1.0).contains(&self.cohesion)
        {
            return Err(TrailError::InvalidStamp);
        }
        Ok(())
    }
}

pub(super) struct GranularProfile {
    grade: Vec2,
    drift: Vec2,
    cohesion: f32,
    fracture: f32,
    repose_grade: f32,
    seed: u32,
    pub(super) rim_share: f64,
}

impl GranularProfile {
    pub(super) fn new(
        contact: GranularSnowContact,
        stamp: &ContactStamp,
        footprint: &Footprint,
    ) -> Self {
        // Clamp input before computing a length, including extreme but finite
        // authored normals. This neighborhood cannot follow a free-fall path.
        let grade = Vec2::from_array(contact.downslope_xz)
            .clamp(Vec2::splat(-2.0), Vec2::splat(2.0))
            .clamp_length_max(1.5);
        let shear = stamp.slip_work_j / (stamp.slip_work_j + 120.0);
        let advance = match stamp.kind {
            ContactKind::Boot => 0.16,
            ContactKind::Slide | ContactKind::Tire => 0.30 + 0.38 * shear,
        };
        let drift = (grade * (1.15 - 0.47 * contact.cohesion) + footprint.direction * advance)
            .clamp_length_max(0.83);
        let fracture = if contact.crust_failed { 1.0 } else { 0.0 };
        Self {
            grade,
            drift,
            cohesion: contact.cohesion,
            fracture,
            repose_grade: 0.48 + 0.36 * contact.cohesion + 0.10 * fracture,
            seed: stamp.support_id as u32 ^ (stamp.support_id >> 32) as u32,
            rim_share: f64::from(
                (0.39
                    + 0.16 * contact.compaction
                    + 0.10 * contact.cohesion
                    + 0.14 * shear
                    + 0.09 * fracture)
                    .min(0.83),
            ),
        }
    }

    /// Irregularity grows toward a failed crust edge. The outsole remains
    /// readable because its tread profile still drives the actual cut.
    pub(super) fn perturb_distance(&self, position: Vec2, distance: f32) -> f32 {
        let wall = (1.0 - (distance - 1.0).abs() / 0.33).clamp(0.0, 1.0);
        let amount = 0.032 + 0.072 * self.fracture + 0.022 * self.cohesion;
        distance + self.grain(position) * wall * amount
    }

    pub(super) fn cut_weight(&self, position: Vec2, weight: f32) -> f32 {
        let variation = 0.08 + 0.10 * self.fracture;
        (weight * (1.0 + variation * self.grain(position))).clamp(0.0, 1.0)
    }

    pub(super) fn rim_weight(
        &self,
        footprint: &Footprint,
        local: Vec2,
        position: Vec2,
        radial: f32,
    ) -> f32 {
        let relative = footprint.offset_from_segment(local);
        let outward = footprint.direction * (relative.x * footprint.length_m)
            + footprint.across * (relative.y * footprint.width_m);
        let direction = outward.normalize_or_zero();
        let carrier = (1.0 + direction.dot(self.drift)).powi(2);
        // Powder fans outward. Cohesive snow stays near the cut and transports
        // larger, more irregular clumps around a failed crust.
        let spread = 1.0 + (radial - 0.5) * (0.66 - self.cohesion * 1.32);
        let chunks = 1.0 + self.grain(position) * (0.32 + 0.23 * self.fracture);
        4.0 * radial * (1.0 - radial) * carrier * spread * chunks
    }

    /// Relax fresh material between adjacent eligible rim cells. Integer
    /// transfers conserve the deposited volume. A fixed rim domain and two
    /// sweeps cap the work.
    pub(super) fn settle(&self, cells: &mut [StampCell], footprint: &Footprint, pitch: f32) {
        let [min_x, min_z] = footprint.min;
        let width = (footprint.max[0] - min_x + 1) as usize;
        let height = (footprint.max[1] - min_z + 1) as usize;
        let grid_slots = |x, z| (z - min_z) as usize * width + (x - min_x) as usize;
        let mut rim_cells = vec![None; width * height];
        for (index, cell) in cells.iter().enumerate() {
            if cell.rim_weight > 0.0 {
                let [x, z] = cell.key.grid();
                rim_cells[grid_slots(x, z)] = Some(index);
            }
        }
        let max_head = self.repose_grade * pitch * HEIGHT_UNITS_M as f32;
        for backwards in [false, true] {
            for step in 0..cells.len() {
                let source = if backwards {
                    cells.len() - 1 - step
                } else {
                    step
                };
                if cells[source].rim_weight <= 0.0 {
                    continue;
                }
                let fresh = cells[source]
                    .after
                    .rim
                    .saturating_sub(cells[source].before.rim);
                if fresh == 0 {
                    continue;
                }
                let [x, z] = cells[source].key.grid();
                let neighbors = super::ADJACENT.iter().filter_map(|&[dx, dz]| {
                    let [nx, nz] = [x + dx, z + dz];
                    if !(min_x..=footprint.max[0]).contains(&nx)
                        || !(min_z..=footprint.max[1]).contains(&nz)
                    {
                        return None;
                    }
                    let target = rim_cells[grid_slots(nx, nz)]?;
                    let base_fall = self.grade.dot(Vec2::new(dx as f32, dz as f32))
                        * pitch
                        * HEIGHT_UNITS_M as f32;
                    let surface_units =
                        |cell: &StampCell| f32::from(cell.after.rim) - f32::from(cell.after.depth);
                    let fall = base_fall + surface_units(&cells[source])
                        - surface_units(&cells[target])
                        - max_head;
                    Some((target, fall))
                });
                let Some((target, excess)) = neighbors.max_by(|a, b| a.1.total_cmp(&b.1)) else {
                    continue;
                };
                let room = RIM_LIMIT - cells[target].after.rim;
                let moved = ((excess.max(0.0) * 0.5) as u16).min(fresh).min(room);
                cells[source].after.rim -= moved;
                cells[target].after.rim += moved;
            }
        }
    }

    fn grain(&self, position: Vec2) -> f32 {
        let width_m = 0.035 + 0.025 * self.cohesion + 0.019 * self.fracture;
        let cell = position / width_m;
        let base = cell.floor();
        let xy = base.as_ivec2();
        let f = cell - base;
        let ease = f * f * (Vec2::splat(3.0) - 2.0 * f);
        let corner = |x, y| {
            let bits = (x as u32).wrapping_mul(0x9e37_79b1)
                ^ (y as u32).wrapping_mul(0x85eb_ca77)
                ^ self.seed;
            let mixed = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
            (mixed >> 8) as f32 * (2.0 / 16_777_215.0) - 1.0
        };
        let [a, b, c, d] = [
            corner(xy.x, xy.y),
            corner(xy.x + 1, xy.y),
            corner(xy.x, xy.y + 1),
            corner(xy.x + 1, xy.y + 1),
        ];
        let near = a + (b - a) * ease.x;
        let far = c + (d - c) * ease.x;
        near + (far - near) * ease.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact_trail::{
        ContactTrail, ContactTrailConfig, PROFILE_RADIUS, TrailMaterial,
        emitters::{BootContact, BootPrintTracker},
    };

    const PITCH_M: f32 = 0.0125;
    const STAMP: ContactStamp = ContactStamp {
        support_id: 67,
        start_xz_m: [-0.20, 0.0],
        end_xz_m: [0.20, 0.0],
        direction_xz: [1.0, 0.0],
        half_length_m: 0.15,
        half_width_m: 0.11,
        load_n: 740.0,
        slip_work_j: 86.0,
        kind: ContactKind::Slide,
        material: TrailMaterial::Snow,
        wetness: 0.17,
    };
    const POWDER: GranularSnowContact = GranularSnowContact {
        cut_depth_m: 0.06,
        downslope_xz: [0.0, 0.54],
        compaction: 0.12,
        cohesion: 0.16,
        crust_failed: false,
    };

    fn field(budget: usize) -> ContactTrail {
        ContactTrail::new(ContactTrailConfig {
            cell_size_m: PITCH_M,
            max_cells: budget,
        })
        .unwrap()
    }

    #[test]
    fn granular_slide_moves_real_deposition_downhill_and_closes_its_volume() {
        for direction in [-1.0, 1.0] {
            let down = GranularSnowContact {
                downslope_xz: [0.0, POWDER.downslope_xz[1] * direction],
                ..POWDER
            };
            let mut field = field(3_000);
            let stamp = field.apply_granular_snow_stamp(STAMP, down).unwrap();
            let mut downslope = 0.0;
            let mut upslope = 0.0;
            for ([x, z], sample) in field.cells(STAMP.support_id) {
                assert!(x.abs() <= 0.20 + STAMP.half_length_m * PROFILE_RADIUS);
                assert!(z.abs() <= STAMP.half_width_m * PROFILE_RADIUS);
                if direction * z > 0.0 {
                    downslope += f64::from(sample.rim_m);
                } else {
                    upslope += f64::from(sample.rim_m);
                }
            }
            let deposited = (downslope + upslope) * f64::from(PITCH_M).powi(2);
            assert!(downslope > upslope * 1.5, "{downslope} <= {upslope}");
            assert!((stamp.rim_added_m3 - deposited).abs() < 1e-9);
            assert!(
                (stamp.rim_added_m3 + stamp.compacted_or_exported_m3 - stamp.excavated_m3).abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn crust_makes_a_distinct_deterministic_surface_that_restores_exactly() {
        let crust = GranularSnowContact {
            compaction: 0.80,
            cohesion: 0.60,
            crust_failed: true,
            ..POWDER
        };
        let run = |profile| {
            let mut field = field(3_000);
            let result = field.apply_granular_snow_stamp(STAMP, profile).unwrap();
            (field.checkpoint(), result)
        };
        let (crust_field, crust_result) = run(crust);
        let (powder_field, powder_result) = run(POWDER);
        assert_ne!(crust_field, powder_field);
        assert!(crust_result.rim_added_m3 > powder_result.rim_added_m3);
        assert_eq!(run(crust), (crust_field.clone(), crust_result));
        assert_eq!(
            ContactTrail::restore(crust_field.clone())
                .unwrap()
                .checkpoint(),
            crust_field,
        );
    }

    #[test]
    fn granular_boot_tracker_debits_incremental_load_and_respects_the_budget() {
        let boot = BootContact {
            support_id: STAMP.support_id,
            center_xz_m: [0.00625, 0.00625],
            forward_xz: STAMP.direction_xz,
            half_length_m: STAMP.half_length_m,
            half_width_m: 0.062,
            load_n: 400.0,
            material: TrailMaterial::Snow,
            wetness: STAMP.wetness,
        };
        let shallow = GranularSnowContact {
            cut_depth_m: 0.025,
            ..POWDER
        };
        let mut small = field(1);
        let mut tracker = BootPrintTracker::default();
        let before = small.checkpoint();
        assert_eq!(
            tracker.update_granular_snow(&mut small, Some(boot), shallow),
            Err(TrailError::Budget),
        );
        assert_eq!(small.checkpoint(), before);

        let mut field = field(3_000);
        let early = tracker
            .update_granular_snow(&mut field, Some(boot), shallow)
            .unwrap()
            .unwrap();
        assert!(early.excavated_m3 > 0.0);
        let planted = field.checkpoint();
        assert_eq!(
            tracker.update_granular_snow(&mut field, Some(boot), shallow),
            Ok(None)
        );
        assert_eq!(field.checkpoint(), planted);
        let loaded = BootContact {
            load_n: 790.0,
            ..boot
        };
        let late = tracker
            .update_granular_snow(&mut field, Some(loaded), POWDER)
            .unwrap()
            .unwrap();
        assert!(late.excavated_m3 > 0.0);
        let max_cut = field
            .cells(boot.support_id)
            .map(|(_, sample)| sample.depth_m)
            .fold(0.0, f32::max);
        assert!(max_cut <= POWDER.cut_depth_m + 0.0001);
        let planted = field.checkpoint();
        let invalid = GranularSnowContact {
            compaction: f32::NAN,
            ..POWDER
        };
        assert_eq!(
            tracker.update_granular_snow(&mut field, Some(loaded), invalid),
            Err(TrailError::InvalidStamp),
        );
        assert_eq!(field.checkpoint(), planted);
    }
}
