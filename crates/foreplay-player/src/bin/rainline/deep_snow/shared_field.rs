// SPDX-License-Identifier: MPL-2.0
//! Conservative material transfers on the K10 and walker contact grid.

use super::{
    BERM_DENSITY, CELL, COLS, Cell, Field, OFFSET, PACKED_DENSITY, POWDER_DENSITY, ROWS, mud_k10,
    road,
};
use crate::foot_surface::{BOOT_HALF_LENGTH_M, BOOT_HALF_WIDTH_M};
use crate::walk::PLAYER_WEIGHT_N;
use bevy_math::Vec2;
use foreplay_physics::xtricky_snow::seasonal::SeasonalContactResponse;
use serde::{Deserialize, Serialize};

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

const GRAVITY_MPS2: f32 = 9.81;
/// Cold-contact sintering rate at -10 C with fully packed, dry snow.
const SINTER_RATE_PER_S: f32 = 0.045;
/// Rate at which exposed above-freezing snow takes liquid into pore space.
const WETTING_RATE_PER_S: f32 = 0.018;
/// Freeze-drying / wind evaporation of held liquid.
const DRYING_RATE_PER_S: f32 = 0.012;
/// Bond loss per second at wetness 1.
const MELT_BOND_RATE_PER_S: f32 = 0.080;
/// Thermal softening above freezing, per second at 4 C and warmer.
const WARM_BOND_RATE_PER_S: f32 = 0.012;
/// Slow gravity-driven advance of the packing history for active material.
const SETTLING_RATE_PER_S: f32 = 0.004;
/// Fraction of an over-height placed column relaxed toward its cap per second.
const SLUMP_RATE_PER_S: f32 = 0.85;
/// A column of unbonded snow can only stand this much of a vertical face.
const WALL_BASE_HEIGHT_M: f32 = 0.045;
/// Cohesive height at full bonding and packing.
const WALL_COHESION_HEIGHT_M: f32 = 0.95;
/// Densest placed snow after collapse (ice is ~917 kg/m3; wet snow ~500).
const MAX_PLACED_DENSITY: f32 = 520.0;
/// Bulk density used to convert an external normal stress into a head of snow.
const PRESSURE_REFERENCE_DENSITY: f32 = 300.0;
/// Work equivalent of one ordinary hand Pack stroke, used to normalize `work_j`.
const PACK_REFERENCE_WORK_J: f32 = 60.0;
/// Default material state of a wall course: well packed, lightly bonded.
pub(crate) const WALL_COURSE_PACKING: f32 = 0.78;
pub(crate) const WALL_COURSE_BOND: f32 = 0.74;
/// A snowball landing is packed by the throw but only weakly bonded at first.
const THROWN_PACKING: f32 = 0.78;
const THROWN_BOND: f32 = 0.30;

/// Deterministic ambient material driver for the shared snow field.
///
/// Rainline's shared field has no temperature or liquid source of its own, so
/// the environment is explicit and time only advances through the fixed
/// `dt` passed to [`Field::advance_material`] (never a wall clock). The normal
/// shared mode uses [`SnowEnvironment::cold_dry`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowEnvironment {
    /// Ambient snow temperature in degrees Celsius.
    pub temperature_c: f32,
    /// Fraction (0..1) of the liquid supply blocked from reaching the snow:
    /// 1 = dry shelter, 0 = exposed rain or ponded melt water.
    pub liquid_insulation: f32,
    /// Near-surface wind speed, m/s. Only accelerates drying; bounded.
    pub wind_mps: f32,
    /// Uniform extra normal load, Pa, on top of the column's own weight
    /// (a person/vehicle/snowman or an overload test). Zero in normal play.
    pub surcharge_pa: f32,
}

impl SnowEnvironment {
    /// Normal shared-snow play: -12 C, fully sheltered liquid, light wind.
    pub(crate) const fn cold_dry() -> Self {
        Self {
            temperature_c: -12.0,
            liquid_insulation: 1.0,
            wind_mps: 1.2,
            surcharge_pa: 0.0,
        }
    }

    /// Warm, rain-soaked comparison fixture for tests and debug hooks.
    pub(crate) const fn warm_wet() -> Self {
        Self {
            temperature_c: 2.5,
            liquid_insulation: 0.0,
            wind_mps: 0.3,
            surcharge_pa: 0.0,
        }
    }

    /// Cold, dry snow carrying a uniform external surcharge.
    pub(crate) const fn loaded(surcharge_pa: f32) -> Self {
        Self {
            surcharge_pa,
            ..Self::cold_dry()
        }
    }

    fn normalized(self) -> Option<Self> {
        if !self.temperature_c.is_finite()
            || !self.liquid_insulation.is_finite()
            || !self.wind_mps.is_finite()
            || !self.surcharge_pa.is_finite()
        {
            return None;
        }
        Some(Self {
            temperature_c: self.temperature_c.clamp(-80.0, 40.0),
            liquid_insulation: self.liquid_insulation.clamp(0.0, 1.0),
            wind_mps: self.wind_mps.clamp(0.0, 40.0),
            surcharge_pa: self.surcharge_pa.clamp(0.0, 100_000.0),
        })
    }
}

impl Default for SnowEnvironment {
    fn default() -> Self {
        Self::cold_dry()
    }
}

/// Telemetry sample of one shared-snow cell (bilinearly interpolated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowMaterialSample {
    pub packing: f32,
    pub bond: f32,
    pub wetness: f32,
    pub age_s: f32,
    pub cut_m: f32,
    pub rim_m: f32,
    pub packed_m: f32,
    pub placed_m: f32,
    pub placed_kg: f64,
    /// Shaded column depth above the bed (all stored snow layers).
    pub height_m: f32,
}

/// Material variables written by a placement (wall course, set-in lump, throw).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowPlacement {
    pub packing: f32,
    pub bond: f32,
    pub wetness: f32,
    /// Absolute surface height (metres) that a set-in fill may not exceed.
    /// `None` stacks freely, as a wall course does.
    pub cap_height_m: Option<f32>,
}

impl SnowPlacement {
    /// A trowelled wall course: packed and already lightly sintered.
    pub(crate) fn wall_course() -> Self {
        Self {
            packing: WALL_COURSE_PACKING,
            bond: WALL_COURSE_BOND,
            wetness: 0.0,
            cap_height_m: None,
        }
    }

    /// A thrown lump that sets into the bed up to `cap_height_m` instead of
    /// stacking a new spike on top.
    pub(crate) fn thrown(cap_height_m: f32) -> Self {
        Self {
            packing: THROWN_PACKING,
            bond: THROWN_BOND,
            wetness: 0.0,
            cap_height_m: Some(cap_height_m),
        }
    }

    /// Legacy `deposit_snow` compatibility: infer a starting state from the
    /// density the caller asked for, without a fill cap.
    pub(crate) fn from_density(density: f32) -> Self {
        let packing =
            ((density - POWDER_DENSITY) / (PACKED_DENSITY - POWDER_DENSITY)).clamp(0.0, 1.0);
        Self {
            packing: (0.35 + 0.65 * packing).min(1.0),
            bond: 0.22 + 0.25 * packing,
            wetness: 0.0,
            cap_height_m: None,
        }
    }

    fn normalized(self) -> Option<Self> {
        if !self.packing.is_finite()
            || !self.bond.is_finite()
            || !self.wetness.is_finite()
            || self.cap_height_m.is_some_and(|cap| !cap.is_finite())
        {
            return None;
        }
        Some(Self {
            packing: self.packing.clamp(0.0, 1.0),
            bond: self.bond.clamp(0.0, 1.0),
            wetness: self.wetness.clamp(0.0, 1.0),
            cap_height_m: self.cap_height_m,
        })
    }
}

/// Receipt of one spatial Pack operation on the shared field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowPackReceipt {
    pub cells: u32,
    /// Total field mass (kg) of the cells the load reached, after packing.
    pub snow_kg: f64,
    /// Loose field mass (powder/rim) moved into the dense `packed_m` layer.
    pub packed_mass_kg: f64,
    /// Geometric field volume removed by compaction (m^3).
    pub compacted_volume_m3: f64,
    pub work_j: f32,
    pub packing_before: f32,
    pub packing_after: f32,
    pub bond_before: f32,
    pub bond_after: f32,
}

/// Receipt of one lump / wall-course placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowPlaceReceipt {
    /// Mass actually accepted by the field; the caller keeps the remainder.
    pub accepted_kg: f64,
    pub volume_m3: f64,
    pub cells: u32,
    pub packing: f32,
    pub bond: f32,
    pub wetness: f32,
    pub cap_height_m: Option<f32>,
    /// Largest fill radius used (the fill fans out when a cap is saturated).
    pub spread_radius_m: f32,
}

/// Receipt of one fixed-step material advance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct SnowMaterialAdvance {
    pub active_cells: u32,
    pub slumping_cells: u32,
    /// Gross geometric volume removed from over-height columns this step.
    pub slumped_volume_m3: f64,
    /// Placed mass moved sideways to lower neighbours to keep the ledger closed.
    pub redistributed_kg: f64,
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

    /// Revision of the shaded / collidable heightfield. Material-only
    /// evolution (sintering, wetting, packing history) advances `revision()`
    /// as well but not this value, so ambient aging does not rebuild the mesh
    /// every fixed tick.
    pub(crate) fn geometry_revision(&self) -> u64 {
        self.revision.wrapping_sub(self.material_revision)
    }

    /// Bilinear telemetry sample of the material state at `point`.
    pub(crate) fn material_sample(&self, point: Vec2) -> SnowMaterialSample {
        if !self.contains(point) {
            return SnowMaterialSample::default();
        }
        let cell = self.cell(point);
        let (_, height_m, _) = self.surface_height(self.lane.local(point), None);
        SnowMaterialSample {
            packing: cell.packing,
            bond: cell.bond,
            wetness: cell.wetness,
            age_s: cell.age_s,
            cut_m: cell.cut_m,
            rim_m: cell.rim_m,
            packed_m: cell.packed_m,
            placed_m: cell.placed_m as f32,
            placed_kg: cell.placed_kg,
            height_m,
        }
    }

    fn cell_surface_height(&self, i: usize) -> f32 {
        self.bed[i] + column_depth(&self.cells[i], self.snow[i]) + self.bow_m[i]
    }

    /// Mass-weighted blend of a placement's state into one cell's placed mass.
    fn add_placed_material(
        &mut self,
        i: usize,
        kg: f64,
        density: f32,
        placement: &SnowPlacement,
    ) {
        if kg <= 0.0 || !kg.is_finite() {
            return;
        }
        let cell = &mut self.cells[i];
        let old_kg = cell.placed_kg;
        let total = old_kg + kg;
        if total <= 0.0 {
            return;
        }
        let old_share = old_kg / total;
        let new_share = kg / total;
        cell.packing =
            (f64::from(cell.packing) * old_share + f64::from(placement.packing) * new_share) as f32;
        cell.bond =
            (f64::from(cell.bond) * old_share + f64::from(placement.bond) * new_share) as f32;
        cell.wetness = (f64::from(cell.wetness) * old_share
            + f64::from(placement.wetness) * new_share) as f32;
        cell.placed_kg = total;
        cell.placed_m += kg / (f64::from(density) * AREA_M2);
        cell.age_s = 0.0;
    }

    /// Apply hand/loader compaction at `point` with the given load and work.
    ///
    /// Loose powder and rim mass moves into the dense `packed_m` layer (same
    /// ledger), and excess pore volume in `placed_m` is squeezed at constant
    /// `placed_kg`. Mass is conserved exactly; only layer depth and the
    /// packing/bond history change. Returns `None` for an invalid radius,
    /// load, work, out-of-field point or a footprint with no snow at all.
    pub(crate) fn pack_surface(
        &mut self,
        point: Vec2,
        radius: f32,
        load_n: f32,
        work_j: f32,
    ) -> Option<SnowPackReceipt> {
        if !point.is_finite()
            || !radius.is_finite()
            || !load_n.is_finite()
            || !work_j.is_finite()
            || !(0.075..=0.85).contains(&radius)
            || !(0.0..=PLAYER_WEIGHT_N * 4.0).contains(&load_n)
            || !(0.0..=600.0).contains(&work_j)
            || load_n <= 0.0
            || work_j <= 0.0
            || !self.contains(point)
            || !road::clears_causeway(point, radius + CELL)
        {
            return None;
        }
        // Same composing exponential as the boot load: splitting one Pack
        // into any sequence of smaller doses gives the same history.
        let dose = f64::from(PACKING_RATE)
            * f64::from((load_n / PLAYER_WEIGHT_N).clamp(0.0, 2.4))
            * f64::from((work_j / PACK_REFERENCE_WORK_J).clamp(0.0, 4.0));
        if dose <= 0.0 {
            return None;
        }
        let nodes = self.nodes(point, radius, |_| true);
        let mut receipt = SnowPackReceipt {
            work_j,
            ..SnowPackReceipt::default()
        };
        let mut weight_sum = 0.0;
        let (mut packing_before, mut packing_after) = (0.0, 0.0);
        let (mut bond_before, mut bond_after) = (0.0, 0.0);
        for (i, weight) in nodes {
            let fraction = 1.0 - (-dose * weight).exp();
            if fraction <= 0.0 {
                continue;
            }
            let snow_depth = self.snow[i];
            let before = self.cells[i];
            let before_volume = column_volume(&before, snow_depth);
            let mut moved = 0.0;
            for layer in [Layer::Powder, Layer::Berm] {
                let wanted = layer.available_kg(self, i) * fraction;
                moved += layer.remove_kg(self, i, wanted);
            }
            let cell = &mut self.cells[i];
            cell.packed_m += (moved / (f64::from(PACKED_DENSITY) * AREA_M2)) as f32;
            let placed_volume = cell.placed_kg / (f64::from(PACKED_DENSITY) * AREA_M2);
            let squeezed = (cell.placed_m - placed_volume).max(0.0) * fraction;
            cell.placed_m -= squeezed;
            let has_material = moved > 0.0
                || squeezed > 0.0
                || column_mass_kg(cell, snow_depth) > MIN_MASS_KG;
            if !has_material {
                if moved > 0.0 {
                    cell.packing = 0.0;
                    cell.bond = 0.0;
                    cell.wetness = 0.0;
                    cell.age_s = 0.0;
                }
                continue;
            }
            // Packing is a history: it rises monotonically under repeated load.
            cell.packing =
                (f64::from(cell.packing) + (1.0 - f64::from(cell.packing)) * fraction) as f32;
            let bond_floor = 0.25 + 0.35 * cell.packing;
            if cell.bond < bond_floor {
                cell.bond += (bond_floor - cell.bond) * fraction as f32;
            }
            cell.age_s = 0.0;
            let after = *cell;
            let after_volume = column_volume(&after, snow_depth);
            receipt.cells += 1;
            receipt.snow_kg += column_mass_kg(&after, snow_depth);
            receipt.packed_mass_kg += moved;
            receipt.compacted_volume_m3 += f64::from((before_volume - after_volume).max(0.0));
            weight_sum += weight;
            packing_before += f64::from(before.packing) * weight;
            packing_after += f64::from(after.packing) * weight;
            bond_before += f64::from(before.bond) * weight;
            bond_after += f64::from(after.bond) * weight;
        }
        if receipt.cells == 0 || weight_sum <= 0.0 {
            return None;
        }
        let inv = 1.0 / weight_sum;
        receipt.packing_before = (packing_before * inv) as f32;
        receipt.packing_after = (packing_after * inv) as f32;
        receipt.bond_before = (bond_before * inv) as f32;
        receipt.bond_after = (bond_after * inv) as f32;
        // The material-state counters advance together; a real height change
        // additionally advances the geometry revision.
        self.revision += 1;
        self.material_revision += 1;
        if receipt.compacted_volume_m3 > 0.0 {
            self.revision += 1;
        }
        Some(receipt)
    }

    /// Deposit a wall course, lump or set-in fill with explicit material state.
    ///
    /// With `cap_height_m == None` the mass is distributed over the footprint
    /// by the existing squared falloff and stacks freely (wall courses).
    /// With a cap, cells only fill up to that absolute surface height; excess
    /// fans out over a bounded radius (up to 2.5x `radius`). Any mass that
    /// still does not fit is reported through `accepted_kg` and stays with the
    /// caller. Nothing is invented or lost.
    pub(crate) fn place_snow_lump(
        &mut self,
        point: Vec2,
        radius: f32,
        mass_kg: f64,
        density: f32,
        placement: SnowPlacement,
    ) -> Option<SnowPlaceReceipt> {
        if !point.is_finite()
            || !radius.is_finite()
            || !mass_kg.is_finite()
            || !density.is_finite()
            || !(0.075..=0.85).contains(&radius)
            || !(MIN_MASS_KG..=240.0).contains(&mass_kg)
            || !(110.0..=650.0).contains(&density)
            || !self.contains(point)
            || !road::clears_causeway(point, radius + CELL)
        {
            return None;
        }
        let placement = placement.normalized()?;
        let cap = placement.cap_height_m;
        let mut radii = vec![radius];
        if cap.is_some() {
            for multiple in [1.5_f32, 2.0, 2.5] {
                let wider = (radius * multiple).min(0.85);
                if wider > *radii.last().unwrap() + 1.0e-4 {
                    radii.push(wider);
                }
            }
        }
        let mut remaining = mass_kg;
        let mut receipt = SnowPlaceReceipt {
            cap_height_m: cap,
            ..SnowPlaceReceipt::default()
        };
        let mut touched: Vec<usize> = Vec::new();
        for &r in &radii {
            if remaining <= MIN_MASS_KG {
                break;
            }
            receipt.spread_radius_m = r;
            if let Some(cap_height) = cap {
                // Water-fill the capped footprint: share by falloff weight,
                // limited per cell by remaining headroom, until it no longer
                // fits or the widened radii run out.
                for _ in 0..64 {
                    if remaining <= MIN_MASS_KG {
                        break;
                    }
                    let nodes = self.nodes(point, r, |_| true);
                    let mut candidates: Vec<(usize, f64, f64)> = Vec::with_capacity(nodes.len());
                    let mut weight_sum = 0.0;
                    for (i, weight) in nodes {
                        let headroom = (cap_height - self.cell_surface_height(i)).max(0.0);
                        let capacity = f64::from(headroom) * AREA_M2 * f64::from(density);
                        if capacity > MIN_MASS_KG {
                            weight_sum += weight;
                            candidates.push((i, weight, capacity));
                        }
                    }
                    if weight_sum <= 0.0 {
                        break;
                    }
                    let mut added = false;
                    for (i, weight, capacity) in candidates {
                        let share = remaining * (weight / weight_sum);
                        let kg = share.min(capacity).min(remaining);
                        if kg > MIN_MASS_KG {
                            self.add_placed_material(i, kg, density, &placement);
                            touched.push(i);
                            receipt.accepted_kg += kg;
                            remaining -= kg;
                            added = true;
                        }
                    }
                    if !added || remaining <= MIN_MASS_KG {
                        break;
                    }
                }
            } else {
                let nodes = self.nodes(point, r, |_| true);
                let weight_sum: f64 = nodes.iter().map(|node| node.1).sum();
                if weight_sum <= 0.0 {
                    continue;
                }
                for (i, weight) in nodes {
                    let kg = remaining * weight / weight_sum;
                    if kg > MIN_MASS_KG {
                        self.add_placed_material(i, kg, density, &placement);
                        touched.push(i);
                        receipt.accepted_kg += kg;
                    }
                }
                remaining = 0.0;
            }
        }
        if touched.is_empty() || receipt.accepted_kg <= 0.0 {
            return Some(receipt);
        }
        touched.sort_unstable();
        touched.dedup();
        receipt.cells = touched.len() as u32;
        receipt.volume_m3 = receipt.accepted_kg / f64::from(density);
        let mut weight = 0.0;
        let (mut packing, mut bond, mut wetness) = (0.0, 0.0, 0.0);
        for &i in &touched {
            let cell = self.cells[i];
            let kg = cell.placed_kg.max(0.0);
            weight += kg;
            packing += f64::from(cell.packing) * kg;
            bond += f64::from(cell.bond) * kg;
            wetness += f64::from(cell.wetness) * kg;
        }
        if weight > 0.0 {
            receipt.packing = (packing / weight) as f32;
            receipt.bond = (bond / weight) as f32;
            receipt.wetness = (wetness / weight) as f32;
        }
        self.revision += 1;
        Some(receipt)
    }

    /// Advance cold sintering, wetting, thermal bond loss and gravitational
    /// settling by one deterministic step, then let over-height placed
    /// columns slump toward their strength-limited height.
    ///
    /// Collapse first densifies the column at constant mass (up to
    /// `MAX_PLACED_DENSITY`); beyond that, placed mass moves to lower
    /// neighbours within one cell, so the ledger stays exactly closed.
    /// Returns a receipt of the step; invalid environments and non-positive
    /// `dt` are rest-state no-ops.
    pub(crate) fn advance_material(
        &mut self,
        dt: f32,
        environment: &SnowEnvironment,
    ) -> SnowMaterialAdvance {
        let Some(environment) = environment.normalized() else {
            return SnowMaterialAdvance::default();
        };
        if !dt.is_finite() || dt <= 0.0 {
            return SnowMaterialAdvance::default();
        }
        let dt = dt.min(0.25);
        let mut receipt = SnowMaterialAdvance::default();
        let cold_factor = ((0.0 - environment.temperature_c) / 10.0).clamp(0.0, 1.0);
        let wet_supply = ((environment.temperature_c + 1.0) / 3.0).clamp(0.0, 1.0)
            * (1.0 - environment.liquid_insulation);
        let warm_factor = (environment.temperature_c / 4.0).clamp(0.0, 1.0);
        let drying = DRYING_RATE_PER_S * (0.30 + (environment.wind_mps / 8.0).min(1.0));

        for i in 0..self.cells.len() {
            let cell = &mut self.cells[i];
            let active = cell.packing > 0.0
                || cell.bond > 0.0
                || cell.wetness > 0.0
                || cell.age_s > 0.0
                || cell.placed_kg > 0.0
                || cell.packed_m > 0.0
                || cell.rim_m > 0.0;
            if !active {
                continue;
            }
            if cell.placed_kg > 0.0
                && cell.placed_m > 0.0
                && cell.packing <= 0.0
                && cell.bond <= 0.0
            {
                // Pre-material saves: derive a starting bond/packing from the
                // stored placed density instead of letting an old wall fall.
                let density = (cell.placed_kg / (cell.placed_m * AREA_M2)) as f32;
                let packing = ((density - POWDER_DENSITY) / (PACKED_DENSITY - POWDER_DENSITY))
                    .clamp(0.35, 0.95);
                cell.packing = packing;
                cell.bond = (0.22 + 0.40 * packing).min(1.0);
            }
            cell.packing = cell.packing.clamp(0.0, 1.0);
            cell.bond = cell.bond.clamp(0.0, 1.0);
            cell.wetness = cell.wetness.clamp(0.0, 1.0);
            if wet_supply > 0.0 && cell.wetness < 1.0 {
                let step = 1.0 - (-WETTING_RATE_PER_S * wet_supply * dt).exp();
                cell.wetness += (1.0 - cell.wetness) * step;
            } else if cell.wetness > 0.0 {
                cell.wetness *= (-drying * dt).exp();
            }
            if cold_factor > 0.0 && cell.bond < 1.0 {
                let rate = SINTER_RATE_PER_S
                    * cold_factor
                    * (0.30 + 0.70 * cell.packing)
                    * (1.0 - cell.wetness);
                if rate > 0.0 {
                    cell.bond += (1.0 - cell.bond) * (1.0 - (-rate * dt).exp());
                }
            }
            if cell.bond > 0.0 {
                let rate = MELT_BOND_RATE_PER_S * cell.wetness + WARM_BOND_RATE_PER_S * warm_factor;
                if rate > 0.0 {
                    cell.bond *= (-rate * dt).exp();
                }
            }
            if cell.packing < 1.0 {
                let rate = SETTLING_RATE_PER_S
                    * (0.35 + 0.65 * cell.wetness + 0.35 * cell.bond);
                cell.packing += (1.0 - cell.packing) * (1.0 - (-rate * dt).exp());
            }
            cell.age_s = (cell.age_s + dt).min(65535.0);
            receipt.active_cells += 1;
        }

        let mut geometry_changed = false;
        for i in 0..self.cells.len() {
            let cell = self.cells[i];
            if cell.placed_kg <= 0.0 || cell.placed_m <= 0.0 {
                continue;
            }
            let cap = f64::from(standing_height_cap(&cell, &environment));
            if cell.placed_m <= cap + 1.0e-4 {
                continue;
            }
            let excess = cell.placed_m - cap;
            let requested = excess * (1.0 - f64::from((-SLUMP_RATE_PER_S * dt).exp()));
            if requested <= 1.0e-6 {
                continue;
            }
            let desired = (cell.placed_m - requested).max(cap);
            let min_m = cell.placed_kg / (f64::from(MAX_PLACED_DENSITY) * AREA_M2);
            if desired >= min_m {
                // Densify at constant mass: the ledger does not change.
                self.cells[i].placed_m = desired;
                self.cells[i].age_s = 0.0;
                receipt.slumping_cells += 1;
                receipt.slumped_volume_m3 += (cell.placed_m - desired) * AREA_M2;
                geometry_changed = true;
                continue;
            }
            // The requested height would exceed the densest packed snow, so
            // shed the mass that no longer fits to lower neighbours.
            let target_m = desired;
            let expel_kg = cell.placed_kg - target_m * f64::from(MAX_PLACED_DENSITY) * AREA_M2;
            if expel_kg <= MIN_MASS_KG {
                continue;
            }
            let row = i / COLS;
            let col = i % COLS;
            let src_surface = self.cell_surface_height(i);
            let mut neighbours = [(0usize, 0.0f64); 8];
            let mut count = 0usize;
            for dr in [-1i32, 0, 1] {
                for dc in [-1i32, 0, 1] {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let r = row as i32 + dr;
                    let c = col as i32 + dc;
                    if r < 0 || c < 0 || r >= ROWS as i32 || c >= COLS as i32 {
                        continue;
                    }
                    let j = r as usize * COLS + c as usize;
                    let surface = self.cell_surface_height(j);
                    neighbours[count] =
                        (j, 1.0 + f64::from((src_surface - surface).max(0.0) / CELL));
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let neighbour_weight: f64 = neighbours[..count].iter().map(|n| n.1).sum();
            let source = cell;
            let mut moved = 0.0;
            for &(j, weight) in &neighbours[..count] {
                let kg = expel_kg * weight / neighbour_weight;
                if kg <= 0.0 {
                    continue;
                }
                let before = self.cells[j];
                let total = before.placed_kg + kg;
                let old_share = before.placed_kg / total;
                let new_share = kg / total;
                let target = &mut self.cells[j];
                target.packing = (f64::from(before.packing) * old_share
                    + f64::from(source.packing) * new_share)
                    as f32;
                target.bond = (f64::from(before.bond) * old_share
                    + f64::from(source.bond) * new_share)
                    as f32;
                target.wetness = (f64::from(before.wetness) * old_share
                    + f64::from(source.wetness) * new_share)
                    as f32;
                target.placed_kg = total;
                target.placed_m += kg / (f64::from(MAX_PLACED_DENSITY) * AREA_M2);
                target.age_s = 0.0;
                moved += kg;
            }
            if moved <= 0.0 {
                continue;
            }
            let kept_kg = cell.placed_kg - moved;
            let source = &mut self.cells[i];
            source.placed_kg = kept_kg;
            source.placed_m = kept_kg / (f64::from(MAX_PLACED_DENSITY) * AREA_M2);
            source.age_s = 0.0;
            receipt.slumping_cells += 1;
            receipt.slumped_volume_m3 += (cell.placed_m - source.placed_m) * AREA_M2;
            receipt.redistributed_kg += moved;
            geometry_changed = true;
        }

        if receipt.active_cells > 0 {
            self.revision += 1;
            self.material_revision += 1;
        }
        if geometry_changed {
            self.revision += 1;
        }
        receipt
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
            // A cell emptied by the shovel must not keep cohesive history for
            // the air that is left behind.
            for &(i, _) in &nodes {
                let snow_depth = self.snow[i];
                let cell = &mut self.cells[i];
                if column_mass_kg(cell, snow_depth) <= MIN_MASS_KG {
                    cell.packing = 0.0;
                    cell.bond = 0.0;
                    cell.wetness = 0.0;
                    cell.age_s = 0.0;
                }
            }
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
        let placement = SnowPlacement::from_density(density);
        for &(i, weight) in &nodes {
            let kg = mass_kg * (weight / weight_sum);
            self.add_placed_material(i, kg, density, &placement);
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
        let mut state_changed = false;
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
            let snow_depth = self.snow[i];
            let cell = &mut self.cells[i];
            let compacted_m = cell.placed_kg / (f64::from(PACKED_DENSITY) * AREA_M2);
            let compression = (cell.placed_m - compacted_m).max(0.0) * fraction;
            cell.placed_m -= compression;
            if column_mass_kg(cell, snow_depth) > MIN_MASS_KG {
                // A real boot load advances the same packing history that the
                // spatial Pack action and wall courses use.
                cell.packing = (f64::from(cell.packing)
                    + (1.0 - f64::from(cell.packing)) * fraction) as f32;
                let bond_floor = 0.25 + 0.35 * cell.packing;
                if cell.bond < bond_floor {
                    cell.bond += (bond_floor - cell.bond) * fraction as f32;
                }
                cell.age_s = 0.0;
                state_changed = true;
            }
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
        if state_changed {
            self.revision += 1;
            self.material_revision += 1;
        }
        changed || state_changed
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

fn column_depth(cell: &Cell, snow: f32) -> f32 {
    (snow - cell.cut_m).max(0.0) + cell.rim_m + cell.packed_m + cell.placed_m as f32
}

fn column_volume(cell: &Cell, snow: f32) -> f64 {
    f64::from(column_depth(cell, snow)) * AREA_M2
}

fn column_mass_kg(cell: &Cell, snow: f32) -> f64 {
    f64::from((snow - cell.cut_m).max(0.0)) * AREA_M2 * f64::from(POWDER_DENSITY)
        + f64::from(cell.rim_m) * AREA_M2 * f64::from(BERM_DENSITY)
        + f64::from(cell.packed_m) * AREA_M2 * f64::from(PACKED_DENSITY)
        + cell.placed_kg
}

/// Culmann-style unconfined height limit: loose snow holds almost no vertical
/// face; cold bonding and packing raise the cap. An external surcharge
/// consumes the same head of snow.
fn standing_height_cap(cell: &Cell, environment: &SnowEnvironment) -> f32 {
    let packing = cell.packing.clamp(0.0, 1.0);
    let bond = cell.bond.clamp(0.0, 1.0);
    let cohesion = bond.powf(0.85) * (0.35 + 0.65 * packing);
    let surcharge_m = environment.surcharge_pa / (PRESSURE_REFERENCE_DENSITY * GRAVITY_MPS2);
    (WALL_BASE_HEIGHT_M + WALL_COHESION_HEIGHT_M * cohesion - surcharge_m).max(0.0)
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
