// SPDX-License-Identifier: MPL-2.0
//! Persist one SoleLoad per boot alongside the trail checkpoint. Call plant
//! once per confirmed strike. The support owns the cut, rim and residue.
//! The coarse causal field supplies adhesion conditions and remembers peak
//! compression at the plant center. Its owner still ticks weather and time.

use super::{ContactStamp, ContactTrail, StampCell, StampReceipt, TrailError, TrailMaterial};
use bevy_math::Vec3;
use foreplay_core::causal_field::{DIRTY_MECH, ResponseCardId, WorldField, WorldFieldCell32};
pub use foreplay_render::weather_surface::contact::ContactFinish;
use foreplay_render::weather_surface::contact::ContactPatch;
use serde::{Deserialize, Serialize};

const CAPACITY_NL: u32 = 40_000_000;
const NL_PER_M3: f64 = 1e12;

// Snow, sand, mud. Mass accounting uses integer volumes at fixed bulk density.
fn tint(amounts: [f32; 3]) -> [f32; 3] {
    let [snow, sand, mud] = amounts;
    let sum = (snow + sand + mud).max(1e-15);
    ((Vec3::new(0.81, 0.87, 0.96) * snow
        + Vec3::new(0.48, 0.31, 0.14) * sand
        + Vec3::new(0.09, 0.046, 0.021) * mud)
        / sum)
        .to_array()
}

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoleLoad {
    carried_nl: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TransferReceipt {
    pub stamp: StampReceipt,
    /// Includes reclaimed residue and a portion of compacted_or_exported_m3.
    pub picked_up_m3: f64,
    pub reclaimed_m3: f64,
    pub deposited_m3: f64,
    pub carried_m3: f64,
    /// Linear color deposited on this strike. Zero when no material was shed.
    pub residue_rgb: [f32; 3],
}

pub(super) struct Exchange {
    load: SoleLoad,
    adhesion: f64,
    deposited: [u32; 3],
    reclaimed: u32,
    fresh: u32,
}

impl SoleLoad {
    /// Remaining snow, sand and mud in nanoliters, in that order.
    pub fn volumes_nl(&self) -> [u32; 3] {
        self.carried_nl
    }

    /// A rejected stamp leaves the trail, load and field unchanged.
    pub fn plant(
        &mut self,
        trail: &mut ContactTrail,
        field: &mut WorldField,
        stamp: ContactStamp,
        ground_y: f32,
    ) -> Result<TransferReceipt, TrailError> {
        let [x, z] = stamp.end_xz_m;
        if !x.is_finite()
            || !z.is_finite()
            || !ground_y.is_finite()
            || self.carried_nl.map(u64::from).iter().sum::<u64>() > u64::from(CAPACITY_NL)
        {
            return Err(TrailError::InvalidStamp);
        }
        let coord = field.world_to_cell(Vec3::new(x, ground_y, z));
        let mut cell = field.get_cell(coord).copied().unwrap_or_else(|| {
            let (card, temp) = match stamp.material {
                TrailMaterial::Snow => (ResponseCardId::PowderSnow, -4.0),
                _ => (ResponseCardId::MuddyLoam, 12.0),
            };
            let mut cell = WorldFieldCell32::with_card(card, temp);
            cell.set_moisture(stamp.wetness);
            cell
        });
        let wet = 0.5 * (cell.moisture() + stamp.wetness);
        let adhesion = match stamp.material {
            TrailMaterial::Snow => 0.014 + 0.032 * wet,
            TrailMaterial::Sand => 0.006 + 0.024 * wet,
            TrailMaterial::Mud => 0.030 + 0.084 * wet,
        } * (0.35 + 0.65 * cell.looseness())
            * (1.0 - 0.65 * cell.compaction());
        let mut exchange = Exchange {
            load: *self,
            adhesion: f64::from(adhesion),
            deposited: [0; 3],
            reclaimed: 0,
            fresh: 0,
        };
        let receipt = trail.apply_stamp_profile(stamp, None, None, Some(&mut exchange))?;
        if receipt.changed_cells > 0 {
            let peak = trail.sample(stamp.support_id, stamp.end_xz_m).compaction;
            cell.set_compaction(cell.compaction().max(peak));
            cell.mark_dirty(DIRTY_MECH, field.epoch);
            field.set_cell(coord, cell);
        }
        *self = exchange.load;
        Ok(TransferReceipt {
            stamp: receipt,
            picked_up_m3: f64::from(exchange.reclaimed + exchange.fresh) / NL_PER_M3,
            reclaimed_m3: f64::from(exchange.reclaimed) / NL_PER_M3,
            deposited_m3: f64::from(exchange.deposited.iter().sum::<u32>()) / NL_PER_M3,
            carried_m3: f64::from(self.carried_nl.iter().sum::<u32>()) / NL_PER_M3,
            residue_rgb: tint(exchange.deposited.map(|n| n as f32)),
        })
    }
}

impl Exchange {
    pub(super) fn apply(&mut self, cells: &mut [StampCell], exported_m3: f64, stamp: ContactStamp) {
        let total = cells
            .iter()
            .map(|c| f64::from(c.contact_weight))
            .sum::<f64>();
        if total <= 0.0 {
            return;
        }
        let pressure = (stamp.load_n / 780.0 + stamp.slip_work_j / 120.0).clamp(0.0, 1.0);
        let shed = self
            .load
            .carried_nl
            .map(|n| f64::from(n) * f64::from(pressure * (0.36 + 0.22 * stamp.wetness)));
        // Cumulative rounding keeps the result independent of partition size.
        let mut previous = [0; 3];
        let mut sum = 0.0;
        for c in cells.iter_mut().filter(|c| c.contact_weight > 0.0) {
            sum += f64::from(c.contact_weight);
            for i in 0..3 {
                let target = (shed[i] * (sum / total)).round() as u32;
                let deposited = (target - previous[i]).min(u32::MAX - c.after.residue_nl[i]);
                previous[i] = target;
                c.after.residue_nl[i] += deposited;
                self.deposited[i] += deposited;
                self.load.carried_nl[i] -= deposited;
            }
        }
        // Reclaim only what was already on the ground before this strike.
        let mut free = CAPACITY_NL - self.load.carried_nl.iter().sum::<u32>();
        for c in cells.iter_mut().filter(|c| c.contact_weight > 0.0) {
            for i in 0..3 {
                let n = ((f64::from(c.before.residue_nl[i])
                    * f64::from(c.contact_weight * pressure * 0.18))
                    as u32)
                    .min(free);
                c.after.residue_nl[i] -= n;
                self.load.carried_nl[i] += n;
                free -= n;
                self.reclaimed += n;
            }
        }
        self.fresh = ((exported_m3 * NL_PER_M3 * self.adhesion) as u32).min(free);
        let source = match stamp.material {
            TrailMaterial::Snow => 0,
            TrailMaterial::Sand => 1,
            TrailMaterial::Mud => 2,
        };
        self.load.carried_nl[source] += self.fresh;
    }
}

impl ContactTrail {
    /// Bilinear equivalent film thickness in meters for snow, sand and mud.
    pub fn residue_m(&self, support_id: u64, xz: [f32; 2]) -> [f32; 3] {
        let scale = (1.0 / (self.cell_area() * NL_PER_M3)) as f32;
        self.interpolate(support_id, xz, |cell| {
            cell.residue_nl.map(|n| n as f32 * scale)
        })
    }

    /// Resolve a linear base color against actual local trail relief.
    pub fn contact_finish(
        &self,
        support_id: u64,
        xz: [f32; 2],
        rgb: [f32; 3],
        pixel_width_m: f32,
        sun: [f32; 3],
    ) -> ContactFinish {
        let center = self.sample(support_id, xz);
        let residue = self.residue_m(support_id, xz);
        let p = self.config.cell_size_m;
        let [x, z] = xz;
        let rise_m = [[x - p, z], [x + p, z], [x, z - p], [x, z + p]]
            .map(|q| self.sample(support_id, q).height_delta_m() - center.height_delta_m());
        // Use optical depth for color mixing. A little dark mud can stain
        // even a much larger volume of snow. Coefficients are in inverse meters.
        let [snow, sand, mud] = residue;
        let optical = [3100.0 * snow, 5400.0 * sand, 18000.0 * mud];
        ContactPatch {
            pitch_m: p,
            rise_m,
            compression: center.compaction,
            wetness: (center.water_depth_m / 0.005 + residue[2] / 0.001).min(1.0),
            optical_depth: optical.iter().sum(),
            residue_rgb: tint(optical),
        }
        .finish(xz, rgb, pixel_width_m, sun)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact_trail::{ContactKind, ContactTrailConfig, PackedContactTrailCheckpoint};

    fn boot(material: TrailMaterial, support_id: u64, x: f32) -> ContactStamp {
        ContactStamp {
            support_id,
            start_xz_m: [x, 0.02],
            end_xz_m: [x, 0.02],
            direction_xz: [1.0, 0.0],
            half_length_m: 0.15,
            half_width_m: 0.06,
            load_n: 780.0,
            slip_work_j: 3.0,
            kind: ContactKind::Boot,
            material,
            wetness: 0.7,
        }
    }

    #[test]
    fn mud_survives_handoff_and_repickup_without_creation() {
        let mut trail = ContactTrail::new(Default::default()).unwrap();
        let mut field = WorldField::new(0.25);
        let mut sole = SoleLoad::default();
        let first = sole
            .plant(
                &mut trail,
                &mut field,
                boot(TrailMaterial::Mud, 1, 0.02),
                0.0,
            )
            .unwrap();
        assert!(
            first.picked_up_m3 > 0.0 && first.picked_up_m3 <= first.stamp.compacted_or_exported_m3
        );
        assert_eq!(first.deposited_m3, 0.0);
        let mud = sole.volumes_nl()[2];
        let snow = boot(TrailMaterial::Snow, 2, 1.02);
        let next = sole.plant(&mut trail, &mut field, snow, 0.0).unwrap();
        assert!(next.deposited_m3 > 0.0);
        assert!(
            (first.carried_m3 + next.picked_up_m3 - next.carried_m3 - next.deposited_m3).abs()
                < 1e-15
        );
        assert_eq!(trail.residue_m(1, snow.end_xz_m), [0.0; 3]);
        assert!(trail.residue_m(2, snow.end_xz_m)[2] > 0.0);
        let card = field
            .get_cell(field.world_to_cell(Vec3::new(1.02, 0.0, 0.02)))
            .unwrap();
        assert!(card.compaction() > 0.15);
        let clean = trail.contact_finish(3, snow.end_xz_m, [0.8; 3], 0.001, [0.0, 1.0, 0.0]);
        let stained = trail.contact_finish(2, snow.end_xz_m, [0.8; 3], 0.001, [0.0, 1.0, 0.0]);
        assert_eq!(clean.rgb, [0.8; 3]);
        assert!(stained.rgb[2] < 0.65 && stained.roughness < clean.roughness);
        let checkpoint = trail.checkpoint();
        let packed = serde_json::to_string(&checkpoint.packed()).unwrap();
        let expanded = serde_json::from_str::<PackedContactTrailCheckpoint>(&packed)
            .unwrap()
            .expand();
        assert_eq!(checkpoint, expanded);
        let mut restored = ContactTrail::restore(expanded).unwrap();
        let mut visitor = SoleLoad::default();
        assert!(
            visitor
                .plant(&mut restored, &mut field, snow, 0.0)
                .unwrap()
                .reclaimed_m3
                > 0.0
        );
        assert_eq!(
            mud,
            sole.volumes_nl()[2]
                + visitor.volumes_nl()[2]
                + restored
                    .cells
                    .values()
                    .map(|c| c.residue_nl[2])
                    .sum::<u32>()
        );
    }

    #[test]
    fn consecutive_snow_prints_lose_mud_and_lighten() {
        let mut trail = ContactTrail::new(Default::default()).unwrap();
        let mut field = WorldField::new(0.25);
        let mut sole = SoleLoad::default();
        sole.plant(
            &mut trail,
            &mut field,
            boot(TrailMaterial::Mud, 1, 0.02),
            0.0,
        )
        .unwrap();
        let mut last = (f32::MAX, 0.0);
        for i in 1..=4 {
            let stamp = boot(TrailMaterial::Snow, 2, i as f32 + 0.02);
            sole.plant(&mut trail, &mut field, stamp, 0.0).unwrap();
            let mud = trail.residue_m(2, stamp.end_xz_m)[2];
            let finish = trail.contact_finish(2, stamp.end_xz_m, [0.8; 3], 0.25, [0.0, 1.0, 0.0]);
            assert!(mud > 0.0 && mud < last.0);
            assert!(finish.albedo[2] > last.1);
            last = (mud, finish.albedo[2]);
        }
    }

    #[test]
    fn over_budget_strikes_leave_all_owners_unchanged() {
        let mut trail = ContactTrail::new(ContactTrailConfig {
            max_cells: 1,
            ..Default::default()
        })
        .unwrap();
        let mut field = WorldField::new(0.25);
        let mut sole = SoleLoad {
            carried_nl: [0, 0, 105],
        };
        let before = sole;
        assert_eq!(
            sole.plant(
                &mut trail,
                &mut field,
                boot(TrailMaterial::Snow, 1, 0.0),
                0.0
            ),
            Err(TrailError::Budget)
        );
        assert_eq!(sole, before);
        assert!(trail.cells.is_empty());
        assert!(field.get_cell(field.world_to_cell(Vec3::ZERO)).is_none());
    }

    #[test]
    fn lighting_responds_to_the_horizon_and_filters_unresolved_detail() {
        let patch = ContactPatch {
            pitch_m: 0.01,
            rise_m: [0.0, 0.01, 0.0, 0.0],
            compression: 0.9,
            wetness: 0.0,
            residue_rgb: [0.0; 3],
            optical_depth: 0.0,
        };
        let read = |x, p, s| patch.finish([x, 0.216], [0.7; 3], p, [s, 0.3, 0.0]);
        assert!(read(0.2, 0.01, 1.0).rgb[0] < read(0.2, 0.01, -1.0).rgb[0]);
        assert_eq!(read(0.2, 0.25, 1.0), read(0.3, 0.25, 1.0));
        for p in [0.0005, 0.005, 0.05] {
            assert_ne!(read(0.2, p, 1.0), read(0.3, p, 1.0));
        }
    }
}
