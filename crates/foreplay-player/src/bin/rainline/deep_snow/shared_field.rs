// SPDX-License-Identifier: MPL-2.0
//! Conservative material transfers on the K10 and walker contact grid.

use super::{
    BERM_DENSITY, CELL, COLS, Field, OFFSET, PACKED_DENSITY, POWDER_DENSITY, ROWS, mud_k10, road,
};
use crate::foot_surface::{BOOT_HALF_LENGTH_M, BOOT_HALF_WIDTH_M};
use crate::walk::PLAYER_WEIGHT_N;
use bevy_math::Vec2;
use foreplay_physics::xtricky_snow::seasonal::SeasonalContactResponse;
use serde::Serialize;

const AREA_M2: f64 = (CELL * CELL) as f64;
const MIN_MASS_KG: f64 = 0.00001;
const BOOT_PRINT_AREA_M2: f32 = 4.0 * BOOT_HALF_LENGTH_M * BOOT_HALF_WIDTH_M;
const NOMINAL_BOOT_PRESSURE_PA: f32 = PLAYER_WEIGHT_N / BOOT_PRINT_AREA_M2;
/// The seasonal path holds a planted boot for this long before applying its
/// contact; the shared path uses the same duration as its reference dose.
const BOOT_CONTACT_REFERENCE_S: f32 = 0.07;
/// `1 - exp(-rate * pressure * time)` composes exactly across any split of the
/// same load-time dose. One ordinary plant (0.78 body weight for 0.07 s)
/// preserves the old ~42% compaction response.
const PACKING_RATE: f32 = 0.70;
const BOOT_COLLAR_SHARE: f64 = 0.18;
const BOOT_COLLAR_REACH_M: f32 = 0.42;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct SnowMass {
    pub powder_kg: f64,
    pub berm_kg: f64,
    pub packed_kg: f64,
    pub placed_kg: f64,
    pub bow_kg: f64,
}

impl SnowMass {
    fn total(self) -> f64 {
        self.powder_kg + self.berm_kg + self.packed_kg + self.placed_kg + self.bow_kg
    }
}

#[derive(Clone, Copy)]
enum Layer {
    Berm,
    Placed,
    Powder,
    Packed,
}

impl Layer {
    fn available_kg(self, field: &Field, i: usize) -> f64 {
        let cell = field.cells[i];
        match self {
            Self::Berm => f64::from(cell.rim_m) * AREA_M2 * f64::from(BERM_DENSITY),
            Self::Placed => cell.placed_kg,
            Self::Powder => {
                f64::from(field.snow[i] - cell.cut_m) * AREA_M2 * f64::from(POWDER_DENSITY)
            }
            Self::Packed => f64::from(cell.packed_m) * AREA_M2 * f64::from(PACKED_DENSITY),
        }
        .max(0.0)
    }

    fn remove_kg(self, field: &mut Field, i: usize, requested_kg: f64) -> f64 {
        let old_kg = self.available_kg(field, i);
        let requested_kg = requested_kg.min(old_kg);
        let cell = &mut field.cells[i];
        match self {
            Self::Berm => remove_depth(&mut cell.rim_m, BERM_DENSITY, requested_kg),
            Self::Placed => {
                if old_kg > 0.0 {
                    cell.placed_kg = (old_kg - requested_kg).max(0.0);
                    cell.placed_m *= cell.placed_kg / old_kg;
                    old_kg - cell.placed_kg
                } else {
                    0.0
                }
            }
            Self::Powder => {
                let density_area = AREA_M2 * f64::from(POWDER_DENSITY);
                let current = f64::from(cell.cut_m);
                let target = current + requested_kg / density_area;
                let mut next = target as f32;
                if f64::from(next) > target {
                    next = next.next_down();
                }
                next = next.clamp(cell.cut_m, field.snow[i]);
                cell.cut_m = next;
                (f64::from(next) - current) * density_area
            }
            Self::Packed => remove_depth(&mut cell.packed_m, PACKED_DENSITY, requested_kg),
        }
    }
}

fn remove_depth(depth: &mut f32, density: f32, requested_kg: f64) -> f64 {
    let density_area = f64::from(density) * AREA_M2;
    let prior = f64::from(*depth);
    let target = (prior - requested_kg / density_area).max(0.0);
    let mut next = target as f32;
    if f64::from(next) < target {
        next = next.next_up();
    }
    *depth = next.min(*depth);
    (prior - f64::from(*depth)) * density_area
}

impl Field {
    pub(crate) fn lane(&self) -> super::Lane {
        self.lane
    }

    pub(crate) fn contains(&self, point: Vec2) -> bool {
        let grid = (self.lane.local(point) - OFFSET) / CELL;
        grid.is_finite()
            && grid.cmpge(Vec2::ZERO).all()
            && grid
                .cmplt(Vec2::new((ROWS - 1) as f32, (COLS - 1) as f32))
                .all()
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn surface_at(&self, point: Vec2) -> f32 {
        if !self.contains(point) {
            return mud_k10::height(point);
        }
        let (bed, depth, _) = self.surface_height(self.lane.local(point), None);
        bed + depth
    }

    pub(crate) fn support_at(&self, point: Vec2) -> f32 {
        self.boot_contact(point).map_or_else(
            || mud_k10::height(point),
            |contact| contact.support_height_m,
        )
    }

    pub(crate) fn berm_at(&self, point: Vec2) -> f32 {
        self.cell(point).rim_m
    }

    pub(crate) fn berm_kg(&self) -> f64 {
        self.mass_breakdown().berm_kg
    }

    pub(crate) fn mass_kg(&self) -> f64 {
        self.mass_breakdown().total()
    }

    pub(crate) fn mass_breakdown(&self) -> SnowMass {
        let mut out = SnowMass {
            bow_kg: f64::from(self.bow_kg),
            ..SnowMass::default()
        };
        for i in 0..self.cells.len() {
            out.powder_kg += Layer::Powder.available_kg(self, i);
            out.berm_kg += Layer::Berm.available_kg(self, i);
            out.packed_kg += Layer::Packed.available_kg(self, i);
            out.placed_kg += self.cells[i].placed_kg;
        }
        out
    }

    pub(crate) fn dig_snow(&mut self, point: Vec2, radius: f32, max_kg: f64) -> f64 {
        if !valid_transfer(self, point, radius, max_kg) {
            return 0.0;
        }
        let nodes = self.nodes(point, radius, |_| true);
        let mut removed = 0.0;
        // Harvest the displaced berm first, keeping the packed wheel track as
        // long as there is usable loose material within the shovel footprint.
        for layer in [Layer::Berm, Layer::Placed, Layer::Powder, Layer::Packed] {
            let capacity: f64 = nodes
                .iter()
                .map(|&(i, weight)| layer.available_kg(self, i) * weight)
                .sum();
            if capacity < MIN_MASS_KG {
                continue;
            }
            let ratio = ((max_kg - removed) / capacity).clamp(0.0, 1.0);
            for &(i, weight) in &nodes {
                let requested =
                    (layer.available_kg(self, i) * weight * ratio).min((max_kg - removed).max(0.0));
                removed += layer.remove_kg(self, i, requested);
            }
            if max_kg - removed < MIN_MASS_KG {
                break;
            }
        }
        if removed > 0.0 {
            self.revision += 1;
        }
        removed
    }

    pub(crate) fn deposit_snow(
        &mut self,
        point: Vec2,
        radius: f32,
        mass_kg: f64,
        density: f32,
    ) -> f64 {
        if !valid_transfer(self, point, radius, mass_kg) || !(110.0..=650.0).contains(&density) {
            return 0.0;
        }
        self.deposit_validated(point, radius, mass_kg, density)
    }

    pub(super) fn deposit_validated(
        &mut self,
        point: Vec2,
        radius: f32,
        mass_kg: f64,
        density: f32,
    ) -> f64 {
        let nodes = self.nodes(point, radius, |_| true);
        let weight_sum: f64 = nodes.iter().map(|node| node.1).sum();
        if weight_sum == 0.0 {
            return 0.0;
        }
        for &(i, weight) in &nodes {
            let kg = mass_kg * (weight / weight_sum);
            self.cells[i].placed_kg += kg;
            self.cells[i].placed_m += kg / (f64::from(density) * AREA_M2);
        }
        self.revision += 1;
        mass_kg
    }

    pub(crate) fn boot_contact(&self, point: Vec2) -> Option<SeasonalContactResponse> {
        self.boot_contact_loaded(point, PLAYER_WEIGHT_N)
    }

    /// Contact response at a specified normal load. The default
    /// [`Self::boot_contact`] uses the standing player's weight; this variant
    /// lets a landing or carried load ask the same material for a larger
    /// instantaneous sink without changing the residual plastic state.
    pub(crate) fn boot_contact_loaded(
        &self,
        point: Vec2,
        load_n: f32,
    ) -> Option<SeasonalContactResponse> {
        if !self.contains(point) {
            return None;
        }
        let (bed, snow_height, _) = self.surface_height(self.lane.local(point), None);
        let cell = self.cell(point);
        let loose = (snow_height - cell.rim_m - cell.packed_m - cell.placed_m as f32).max(0.0);
        let placed_density = (cell.placed_kg / (cell.placed_m * AREA_M2).max(1.0e-9)) as f32;
        let loaded = if load_n.is_finite() {
            load_n.clamp(0.0, PLAYER_WEIGHT_N * 2.0)
        } else {
            PLAYER_WEIGHT_N
        };
        let pressure_pa = loaded / BOOT_PRINT_AREA_M2;
        let load_scale = (0.75 + 0.25 * pressure_pa / NOMINAL_BOOT_PRESSURE_PA).clamp(0.75, 1.25);
        // The boot sinks nearly through fresh powder and rides higher in ruts
        // or in blocks built from packed snow. The slope limiter uses the same
        // support evaluated here, independently of the optical height mesh.
        let depth = snow_height.max(0.0);
        let penetration = (loose * 0.92 * load_scale
            + cell.rim_m * 0.64
            + cell.packed_m * 0.075
            + cell.placed_m as f32
                * (0.94 - 0.0021 * placed_density).clamp(0.065, 0.65)
                * load_scale)
            .min(depth);
        Some(SeasonalContactResponse {
            bed_height_m: bed,
            surface_height_m: bed + depth,
            support_height_m: bed + (depth - penetration).max(0.0),
            penetration_m: penetration,
            pressure_pa,
            grip: if depth < 0.01 {
                0.80
            } else {
                0.64 - 0.17 * (loose / depth).clamp(0.0, 1.0)
            },
            drag: 0.17 + penetration.clamp(0.0, 0.85),
            ..SeasonalContactResponse::default()
        })
    }

    /// Apply a plastic boot load for `contact_s` seconds.
    ///
    /// The remaining powder/berm mass and the excess pore volume of placed
    /// snow relax as `exp(-rate * weight * dose)`, so splitting one contact
    /// into any number of equal-load substeps gives the same result. No
    /// per-cell dose is stored, and a zero-load or zero-duration call is a
    /// rest-state no-op.
    pub(crate) fn pack_boot(
        &mut self,
        point: Vec2,
        direction: Vec2,
        load_n: f32,
        contact_s: f32,
    ) -> bool {
        if !self.contains(point)
            || !road::clears_causeway(point, 0.46)
            || !load_n.is_finite()
            || !contact_s.is_finite()
            || load_n <= 0.0
            || contact_s <= 0.0
        {
            return false;
        }
        let direction = direction.normalize_or(Vec2::Y);
        let dose = f64::from((load_n / PLAYER_WEIGHT_N).clamp(0.0, 2.4))
            * f64::from(contact_s / BOOT_CONTACT_REFERENCE_S)
            * f64::from(PACKING_RATE);
        if dose <= 0.0 {
            return false;
        }
        let nodes = self.nodes(point, 0.24, |delta| {
            let tread = bevy_math::Vec2::new(
                delta.dot(direction) / 0.20,
                delta.dot(direction.perp()) / 0.09,
            );
            tread.length_squared() <= 1.0
        });
        // Push a share of each compacted print's displaced mass into the
        // existing berm layer just outside the sole. This reads as a local
        // collar around a deep plant and reuses the same material ledger.
        let collar_nodes = self.nodes(point, BOOT_COLLAR_REACH_M, |delta| {
            let tread = Vec2::new(
                delta.dot(direction) / 0.20,
                delta.dot(direction.perp()) / 0.09,
            );
            let radius_squared = tread.length_squared();
            (1.08..=2.56).contains(&radius_squared)
        });
        let collar_weight: f64 = collar_nodes.iter().map(|&(_, weight)| weight).sum();
        let collar_share = if collar_weight > 0.0 {
            BOOT_COLLAR_SHARE
        } else {
            0.0
        };
        let mut changed = false;
        let mut collar_kg = 0.0;
        for (i, weight) in nodes {
            let fraction = 1.0 - (-dose * weight).exp();
            if fraction <= 0.0 {
                continue;
            }
            let mut displaced_kg = 0.0;
            for layer in [Layer::Powder, Layer::Berm] {
                let wanted = layer.available_kg(self, i) * fraction;
                displaced_kg += layer.remove_kg(self, i, wanted);
            }
            let pushed_kg = displaced_kg * collar_share;
            let packed_kg = displaced_kg - pushed_kg;
            collar_kg += pushed_kg;
            self.cells[i].packed_m += (packed_kg / (f64::from(PACKED_DENSITY) * AREA_M2)) as f32;
            let cell = &mut self.cells[i];
            let compacted_m = cell.placed_kg / (f64::from(PACKED_DENSITY) * AREA_M2);
            let compression = (cell.placed_m - compacted_m).max(0.0) * fraction;
            cell.placed_m -= compression;
            changed |= displaced_kg > 0.0 || compression > 0.0;
        }
        if collar_weight > 0.0 && collar_kg > 0.0 {
            for (i, weight) in collar_nodes {
                let kg = collar_kg * weight / collar_weight;
                self.cells[i].rim_m += (kg / (f64::from(BERM_DENSITY) * AREA_M2)) as f32;
            }
            changed = true;
        }
        if changed {
            self.revision += 1;
        }
        changed
    }

    pub(crate) fn blocks_wall(&self, from: Vec2, to: Vec2) -> bool {
        let delta = to - from;
        if delta.length_squared() < 1.0e-8 {
            return false;
        }
        let ahead = from + delta.normalize() * 0.25;
        self.cell(ahead).placed_m > 0.24 && self.support_at(ahead) - self.support_at(from) > 0.19
    }

    fn nodes(&self, point: Vec2, radius: f32, mask: impl Fn(Vec2) -> bool) -> Vec<(usize, f64)> {
        let local = self.lane.local(point);
        let grid = ((local - OFFSET) / CELL).floor().as_ivec2();
        let span = (radius / CELL).ceil() as i32 + 1;
        let radius_squared = radius.powi(2);
        let mut samples = Vec::new();
        for x in (grid.x - span).max(0)..=(grid.x + span).min(ROWS as i32 - 1) {
            for z in (grid.y - span).max(0)..=(grid.y + span).min(COLS as i32 - 1) {
                let delta = OFFSET + Vec2::new(x as f32, z as f32) * CELL - local;
                // Rotate the grid offset back to world axes for boot masks.
                let world_delta = self.lane.forward * delta.x + self.lane.across() * delta.y;
                let weight = (1.0 - delta.length_squared() / radius_squared).max(0.0);
                if weight > 0.0 && mask(world_delta) {
                    samples.push((x as usize * COLS + z as usize, f64::from(weight.powi(2))));
                }
            }
        }
        samples
    }
}

fn valid_transfer(field: &Field, point: Vec2, radius: f32, mass_kg: f64) -> bool {
    field.contains(point)
        && (0.075..=0.85).contains(&radius)
        && (MIN_MASS_KG..=240.0).contains(&mass_kg)
        && road::clears_causeway(point, radius + CELL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep_snow::Lane;

    fn deep_point() -> (Lane, Vec2) {
        let lane = Lane::new().unwrap();
        let point = lane.point(4.2, 0.15);
        (lane, point)
    }

    fn field() -> (Lane, Vec2, Field) {
        let (lane, point) = deep_point();
        (lane, point, Field::new(lane))
    }

    #[test]
    fn boot_load_partitioning_and_load_dependence_are_continuous() {
        let (lane, point, mut single) = field();
        let load = PLAYER_WEIGHT_N * 0.78;
        let time = BOOT_CONTACT_REFERENCE_S;
        assert!(single.pack_boot(point, lane.forward, load, time));

        let mut split = Field::new(lane);
        for _ in 0..7 {
            assert!(split.pack_boot(point, lane.forward, load, time / 7.0));
        }
        for (a, b) in single.cells.iter().zip(&split.cells) {
            assert!((a.cut_m - b.cut_m).abs() < 2.0e-6);
            assert!((a.rim_m - b.rim_m).abs() < 2.0e-6);
            assert!((a.packed_m - b.packed_m).abs() < 2.0e-6);
            assert!((a.placed_m - b.placed_m).abs() < 2.0e-6);
            assert!((a.placed_kg - b.placed_kg).abs() < 2.0e-6);
        }
        assert!((single.surface_at(point) - split.surface_at(point)).abs() < 2.0e-5);
        let split_mass_delta = (single.mass_kg() - split.mass_kg()).abs();
        assert!(
            split_mass_delta < 1.0e-6,
            "split mass delta {split_mass_delta}"
        );

        let (_, _, mut light) = field();
        assert!(light.pack_boot(point, lane.forward, load * 0.5, time));
        assert!(single.surface_at(point) < light.surface_at(point));
        let nominal_contact = light.boot_contact(point).unwrap();
        assert!((nominal_contact.pressure_pa - NOMINAL_BOOT_PRESSURE_PA).abs() < 1.0);
        let light_contact = light
            .boot_contact_loaded(point, PLAYER_WEIGHT_N * 0.45)
            .unwrap();
        let heavy_contact = light
            .boot_contact_loaded(point, PLAYER_WEIGHT_N * 1.2)
            .unwrap();
        assert!(light_contact.penetration_m < nominal_contact.penetration_m);
        assert!(nominal_contact.penetration_m < heavy_contact.penetration_m);
    }

    #[test]
    fn repeated_boot_passes_harden_and_empty_contacts_are_rest_stable() {
        let (lane, point, mut snow) = field();
        let load = PLAYER_WEIGHT_N * 0.78;
        let initial = snow.mass_breakdown();
        let penetration0 = snow.boot_contact(point).unwrap().penetration_m;

        assert!(snow.pack_boot(point, lane.forward, load, BOOT_CONTACT_REFERENCE_S));
        let first = snow.mass_breakdown();
        let penetration1 = snow.boot_contact(point).unwrap().penetration_m;
        assert!(snow.pack_boot(point, lane.forward, load, BOOT_CONTACT_REFERENCE_S));
        let second = snow.mass_breakdown();
        let penetration2 = snow.boot_contact(point).unwrap().penetration_m;

        let first_packed = first.packed_kg - initial.packed_kg;
        let second_packed = second.packed_kg - first.packed_kg;
        assert!(first_packed > 0.0 && second_packed > 0.0);
        assert!(
            second_packed < first_packed,
            "repeated packing must harden, not keep the same bite"
        );
        assert!(penetration0 > penetration1 && penetration1 > penetration2);

        let before = serde_json::to_value(&snow).unwrap();
        let revision = snow.revision();
        assert!(!snow.pack_boot(point, lane.forward, 0.0, BOOT_CONTACT_REFERENCE_S));
        assert!(!snow.pack_boot(point, lane.forward, load, 0.0));
        assert!(!snow.pack_boot(point, lane.forward, f32::NAN, 0.3));
        assert_eq!(snow.revision(), revision);
        assert_eq!(serde_json::to_value(&snow).unwrap(), before);
    }

    #[test]
    fn boot_compaction_conserves_mass_builds_a_collar_and_reopens() {
        let (lane, point, mut snow) = field();
        let before = snow.mass_breakdown();
        let total = snow.mass_kg();
        assert!(snow.pack_boot(
            point,
            lane.forward,
            PLAYER_WEIGHT_N * 0.78,
            BOOT_CONTACT_REFERENCE_S,
        ));
        let after = snow.mass_breakdown();
        let mass_delta = (snow.mass_kg() - total).abs();
        assert!(mass_delta < 1.0e-6, "boot mass delta {mass_delta}");
        assert!(after.powder_kg < before.powder_kg);
        assert!(after.packed_kg > before.packed_kg);
        assert!(
            after.berm_kg > before.berm_kg,
            "the displaced sole snow must build a collar"
        );
        let ledger_delta = (after.total() - before.total()).abs();
        assert!(ledger_delta < 1.0e-6, "collar ledger delta {ledger_delta}");

        let saved = serde_json::to_vec(&snow).unwrap();
        let mut reopened: Field = serde_json::from_slice(&saved).unwrap();
        assert!((reopened.mass_kg() - total).abs() < 1.0e-6);
        assert_eq!(reopened.revision(), snow.revision());
        assert_eq!(
            serde_json::to_value(&reopened).unwrap(),
            serde_json::to_value(&snow).unwrap()
        );

        let load = PLAYER_WEIGHT_N * 0.78;
        assert!(snow.pack_boot(point, lane.forward, load, BOOT_CONTACT_REFERENCE_S));
        assert!(reopened.pack_boot(point, lane.forward, load, BOOT_CONTACT_REFERENCE_S));
        assert_eq!(
            serde_json::to_value(&reopened).unwrap(),
            serde_json::to_value(&snow).unwrap()
        );
    }
}
