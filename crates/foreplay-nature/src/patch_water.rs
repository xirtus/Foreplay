// SPDX-License-Identifier: MPL-2.0
//! Part 2: Per-patch plant water, drought droop/recovery/death, cut grass height, and dung return.
//!
//! This is an overlay paired 1:1 with [`foreplay_ground::GroundMap`], NOT a competing ground map.
//! Every write to water saturation, film, or living cover syncs back through `GroundMap::update_in`.

use bevy_math::Vec2;
use foreplay_ground::GroundMap;

use crate::bite::{BiteReceipt, FoodClass, MouthKernel};
use crate::provenance::Quantity;

/// Living state of plants on a patch during a dry spell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlantHealth {
    #[default]
    Thriving,
    /// Growth halted after water stress (~76 h for ryegrass), leaves still upright.
    Stopped,
    /// Reversible turgor loss (leaves droop; rewatering restores RWC within hours).
    Drooping,
    /// Tissue yellowing/browning after prolonged drought.
    Browning,
    /// Irreversible death; watering no longer restores the patch.
    Dead,
}

/// Per-patch microclimate drivers fed by rain, streams, terrain slope, canopy shade, and irrigation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchEnv {
    /// Rain falling on this patch (m/s).
    pub rain_m_s: f32,
    /// Stream seepage or lateral inflow (m/s equivalent).
    pub stream_in_m_s: f32,
    /// Canopy shade in 0 (open sun) .. 1 (full shade). Cuts evaporative loss.
    pub shade: f32,
    /// Terrain slope tangent (0 flat .. 1 = 45°). Increases surface runoff.
    pub slope: f32,
    /// Whether this patch is watered (for the half-watered / half-dry year experiment).
    pub irrigated: bool,
    /// Potential atmospheric evaporation rate (m/s) in open sun.
    pub potential_et_m_s: f32,
}

impl Default for PatchEnv {
    fn default() -> Self {
        Self {
            rain_m_s: 0.0,
            stream_in_m_s: 0.0,
            shade: 0.0,
            slope: 0.0,
            irrigated: false,
            potential_et_m_s: 6.0e-8,
        }
    }
}

/// Measured perennial ryegrass drought timings from PMC6440318.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RyegrassDroughtModel {
    pub stop_growth_hours: Quantity<f32>,
    pub full_rwc: Quantity<f32>,
    pub wilted_rwc_at_120h: Quantity<f32>,
    pub recovery_rwc_after_8h: Quantity<f32>,
    pub wilting_hours: Quantity<f32>,
    pub recovery_hours: Quantity<f32>,
    /// Named guess: hours below wilting RWC before irreversible browning/death.
    pub fatal_dry_hours: Quantity<f32>,
    /// Named guess: browning threshold RWC below which leaves begin to turn straw.
    pub browning_rwc: Quantity<f32>,
}

impl RyegrassDroughtModel {
    pub const MEASURED: Self = Self {
        stop_growth_hours: Quantity::measured(
            76.0,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Ryegrass stopped growing after ~76 h without water",
        ),
        full_rwc: Quantity::measured(
            0.94,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Initial leaf relative water content (94%)",
        ),
        wilted_rwc_at_120h: Quantity::measured(
            0.27,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Leaf relative water content after 120 h without water (27%)",
        ),
        recovery_rwc_after_8h: Quantity::measured(
            0.92,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Leaf relative water content 8 h after rewatering (92%)",
        ),
        wilting_hours: Quantity::measured(
            120.0,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Duration of drought from 94% to 27% leaf RWC",
        ),
        recovery_hours: Quantity::measured(
            8.0,
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318",
            "Time to recover from 27% to 92% leaf RWC after watering",
        ),
        fatal_dry_hours: Quantity::guess(
            240.0,
            "No death-threshold duration cited in the first search; set to 2x wilting time (10 days dry)",
        ),
        browning_rwc: Quantity::guess(
            0.40,
            "Approximate RWC threshold where reversible droop starts turning irreversibly brown",
        ),
    };
}

/// View handed directly to `foreplay-flora` blade rendering per cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwardSample {
    /// Current blade height divided by natural height, in 0..=1.
    pub height_scale: f32,
    /// Droop angle weight from turgor loss, in 0..=1.
    pub droop: f32,
    /// Maps cleanly to `foreplay_flora::GrassPose::senescence`, in 0..=1.
    pub senescence: f32,
    /// Freshly bitten/torn blade tip weight, in 0..=1.
    pub torn_tip: f32,
    pub health: PlantHealth,
}

/// Authoritative per-cell plant water and grazing height state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchState {
    /// Available soil moisture fraction, 0..=1.
    pub soil_water: f32,
    /// Leaf relative water content, 0..=1.
    pub leaf_rwc: f32,
    /// Current cut grass height (m).
    pub grass_height_m: f32,
    /// Uncut ceiling height (m).
    pub natural_height_m: f32,
    /// Torn-tip marker set by grazing, decays slowly as blades regrow.
    pub torn_tip: f32,
    /// Organic nutrient return deposited as dung (kg/m^2).
    pub dung_kg_m2: f32,
    /// Consecutive hours spent under water stress.
    pub dry_hours: f32,
    pub health: PlantHealth,
    pub droop: f32,
    pub brown: f32,
}

impl PatchState {
    #[must_use]
    pub fn healthy(natural_height_m: f32) -> Self {
        let h = natural_height_m.max(0.02);
        Self {
            soil_water: 0.75,
            leaf_rwc: RyegrassDroughtModel::MEASURED.full_rwc.value,
            grass_height_m: h,
            natural_height_m: h,
            torn_tip: 0.0,
            dung_kg_m2: 0.0,
            dry_hours: 0.0,
            health: PlantHealth::Thriving,
            droop: 0.0,
            brown: 0.0,
        }
    }

    #[must_use]
    pub fn flora_sample(&self) -> SwardSample {
        SwardSample {
            height_scale: (self.grass_height_m / self.natural_height_m.max(1e-3)).clamp(0.0, 1.0),
            droop: self.droop,
            senescence: self.brown,
            torn_tip: self.torn_tip,
            health: self.health,
        }
    }
}

/// Overlay aligned 1:1 with [`foreplay_ground::GroundMap`].
#[derive(Clone, Debug)]
pub struct PatchField {
    n: [usize; 2],
    cell_m: f32,
    corner_xz: [f32; 2],
    model: RyegrassDroughtModel,
    cells: Vec<PatchState>,
    total_dung_kg: f32,
}

impl PatchField {
    /// Creates a healthy patch overlay matching `ground`'s exact dimensions and frame.
    #[must_use]
    pub fn matching(ground: &GroundMap, natural_height_m: f32) -> Self {
        let n = ground.size();
        let frame = ground.frame();
        Self {
            n,
            cell_m: frame[2],
            corner_xz: [frame[0], frame[1]],
            model: RyegrassDroughtModel::MEASURED,
            cells: vec![PatchState::healthy(natural_height_m); n[0] * n[1]],
            total_dung_kg: 0.0,
        }
    }

    #[must_use]
    pub fn size(&self) -> [usize; 2] {
        self.n
    }

    #[must_use]
    pub fn cell_m(&self) -> f32 {
        self.cell_m
    }

    #[must_use]
    pub fn total_dung_kg(&self) -> f32 {
        self.total_dung_kg
    }

    #[must_use]
    pub fn cell(&self, x: usize, z: usize) -> &PatchState {
        &self.cells[z * self.n[0] + x]
    }

    #[must_use]
    pub fn cell_mut(&mut self, x: usize, z: usize) -> &mut PatchState {
        &mut self.cells[z * self.n[0] + x]
    }

    #[must_use]
    pub fn center_of(&self, x: usize, z: usize) -> Vec2 {
        Vec2::new(
            self.corner_xz[0] + (x as f32 + 0.5) * self.cell_m,
            self.corner_xz[1] + (z as f32 + 0.5) * self.cell_m,
        )
    }

    fn assert_matches_ground(&self, ground: &GroundMap) {
        let g_size = ground.size();
        let g_frame = ground.frame();
        assert_eq!(
            g_size, self.n,
            "PatchField size {:?} does not match GroundMap size {:?}",
            self.n, g_size
        );
        const EPS: f32 = 1e-6;
        assert!(
            (g_frame[0] - self.corner_xz[0]).abs() <= EPS
                && (g_frame[1] - self.corner_xz[1]).abs() <= EPS
                && (g_frame[2] - self.cell_m).abs() <= EPS,
            "PatchField frame [{}, {}, {}] does not match GroundMap frame {:?}",
            self.corner_xz[0], self.corner_xz[1], self.cell_m, g_frame
        );
    }

    /// Advances every patch by `dt_s` seconds and mirrors `sat` and `growth` into `ground`.
    pub fn step(
        &mut self,
        dt_s: f32,
        env_at: impl Fn(usize, usize, Vec2) -> PatchEnv,
        ground: &mut GroundMap,
    ) {
        self.assert_matches_ground(ground);
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let dt_h = dt_s / 3600.0;
        let m = self.model;
        let dry_rate_per_h = (m.full_rwc.value - m.wilted_rwc_at_120h.value) / m.wilting_hours.value;
        let recover_rate_per_h =
            (m.recovery_rwc_after_8h.value - m.wilted_rwc_at_120h.value) / m.recovery_hours.value;
        let (nx, nz) = (self.n[0], self.n[1]);
        let cell_m = self.cell_m;
        let corner = self.corner_xz;

        for z in 0..nz {
            for x in 0..nx {
                let xz = Vec2::new(
                    corner[0] + (x as f32 + 0.5) * cell_m,
                    corner[1] + (z as f32 + 0.5) * cell_m,
                );
                let env = env_at(x, z, xz);
                let p = &mut self.cells[z * nx + x];

                // Surface runoff grows with slope; shade suppresses evapotranspiration.
                let slope = if env.slope.is_finite() {
                    env.slope.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let shade = if env.shade.is_finite() {
                    env.shade.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let finite_nonneg = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
                let runoff = slope * 0.65;
                let rain_in = finite_nonneg(env.rain_m_s) * (1.0 - runoff);
                let irrigation_in = if env.irrigated { 2.0e-7 } else { 0.0 };
                let supply_m_s = rain_in + finite_nonneg(env.stream_in_m_s) + irrigation_in;
                let et_m_s = finite_nonneg(env.potential_et_m_s) * (1.0 - 0.55 * shade);

                // Storage depth scale (~0.025 m plant-available top layer: guess).
                let delta_soil = (supply_m_s - et_m_s) * dt_s / 0.025;
                p.soil_water = (p.soil_water + delta_soil).clamp(0.0, 1.0);

                if p.health == PlantHealth::Dead {
                    p.leaf_rwc = p.leaf_rwc.min(0.2);
                    p.droop = 1.0;
                    p.brown = 1.0;
                    continue;
                }

                let watered = env.irrigated || supply_m_s > et_m_s * 1.1 || p.soil_water >= 0.35;
                if watered {
                    p.leaf_rwc = (p.leaf_rwc + recover_rate_per_h * dt_h).min(m.full_rwc.value);
                    p.dry_hours = (p.dry_hours - dt_h * 4.0).max(0.0);
                    if p.leaf_rwc >= 0.80 {
                        p.health = PlantHealth::Thriving;
                    } else {
                        p.health = PlantHealth::Drooping;
                    }
                    // Recover upright posture while green tissue survives.
                    p.droop = ((m.full_rwc.value - p.leaf_rwc)
                        / (m.full_rwc.value - m.wilted_rwc_at_120h.value))
                        .clamp(0.0, 1.0);
                } else {
                    let shade_scale = 1.0 - 0.45 * shade;
                    p.dry_hours += dt_h * shade_scale;
                    p.leaf_rwc = (p.leaf_rwc - dry_rate_per_h * dt_h * shade_scale)
                        .clamp(0.15, m.full_rwc.value);
                    p.droop = ((m.full_rwc.value - p.leaf_rwc)
                        / (m.full_rwc.value - m.wilted_rwc_at_120h.value))
                        .clamp(0.0, 1.0);
                    if p.dry_hours >= m.fatal_dry_hours.value {
                        p.health = PlantHealth::Dead;
                        p.brown = 1.0;
                        p.droop = 1.0;
                    } else if p.leaf_rwc <= m.browning_rwc.value {
                        p.health = PlantHealth::Browning;
                        p.brown = (p.brown + 0.015 * dt_h).min(1.0);
                    } else if p.leaf_rwc <= 0.50 {
                        // Reversible turgor loss (leaves droop) after growth halts and before browning.
                        p.health = PlantHealth::Drooping;
                    } else if p.dry_hours >= m.stop_growth_hours.value {
                        p.health = PlantHealth::Stopped;
                    } else {
                        p.health = PlantHealth::Thriving;
                    }
                }

                // Grass regrows and heals torn/browned tissue only while thriving; dung accelerates regrowth slightly.
                if p.health == PlantHealth::Thriving {
                    if p.grass_height_m < p.natural_height_m {
                        let nutrient = 1.0 + (p.dung_kg_m2 * 2.0).min(1.0);
                        let grow_m = 4.0e-7 * nutrient * dt_s;
                        p.grass_height_m = (p.grass_height_m + grow_m).min(p.natural_height_m);
                    }
                    // Torn tips heal even after a shallow cut reaches natural height.
                    p.torn_tip = (p.torn_tip - dt_h * 0.02).max(0.0);
                    // Surviving grass slowly replaces dead brown blades while thriving (never when Dead).
                    p.brown = (p.brown - dt_h * 0.001).max(0.0);
                }
            }
        }

        // Mirror moisture and living cover back into the single shared GroundMap.
        let (nx, cells) = (self.n[0], &self.cells);
        ground.update(|k, cell| {
            let p = &cells[k];
            let cover = (p.grass_height_m / p.natural_height_m.max(1e-3)).clamp(0.0, 1.0);
            let alive = 1.0 - p.brown;
            cell.sat = p.soil_water;
            cell.growth = (cover * alive - 1.0).clamp(-1.0, 0.0);
            let _ = nx;
        });
    }

    /// Applies a soft Gaussian mouth bite to the sward heightmap and syncs the changed area into
    /// `ground`. Returns a conserved [`BiteReceipt`].
    pub fn apply_mouth_bite(
        &mut self,
        eater_id: u32,
        target_id: u32,
        kernel: &MouthKernel,
        bulk_density_kg_m3: f32,
        ground: &mut GroundMap,
    ) -> BiteReceipt {
        self.assert_matches_ground(ground);
        let cell_area = self.cell_m * self.cell_m;
        let density = if bulk_density_kg_m3.is_finite() && bulk_density_kg_m3 > 0.0 {
            bulk_density_kg_m3
        } else {
            0.0
        };
        if !kernel.cut_height_m.is_finite() || !kernel.center_xz.is_finite() {
            let remaining_kg: f32 = self
                .cells
                .iter()
                .map(|p| p.grass_height_m * cell_area * density)
                .sum();
            return BiteReceipt::empty(eater_id, target_id, FoodClass::GrassBlade, remaining_kg);
        }
        let cut_height_m = kernel.cut_height_m.max(0.0);
        let reach = kernel.reach_m();
        let area = ground.around(kernel.center_xz.x, kernel.center_xz.y, reach);
        let (mut removed_kg, mut tip_sum, mut touched) = (0.0_f32, 0.0_f32, 0u32);
        let (nx, corner, cell_m) = (self.n[0], self.corner_xz, self.cell_m);

        for z in area.at[1]..area.at[1] + area.size[1] {
            for x in area.at[0]..area.at[0] + area.size[0] {
                let xz = Vec2::new(
                    corner[0] + (x as f32 + 0.5) * cell_m,
                    corner[1] + (z as f32 + 0.5) * cell_m,
                );
                let w = kernel.weight_at(xz);
                if !w.is_finite() || w <= 1e-4 {
                    continue;
                }
                let p = &mut self.cells[z * nx + x];
                if p.grass_height_m <= cut_height_m {
                    continue;
                }
                let new_h = (p.grass_height_m + (cut_height_m - p.grass_height_m) * w)
                    .clamp(0.0, p.grass_height_m);
                let dh = (p.grass_height_m - new_h).max(0.0);
                if dh <= 0.0 {
                    continue;
                }
                p.grass_height_m = new_h;
                p.torn_tip = p.torn_tip.max(w);
                removed_kg += dh * cell_area * density;
                tip_sum += p.torn_tip;
                touched += 1;
            }
        }

        let cells = &self.cells;
        ground.update_in(area, |k, cell| {
            let p = &cells[k];
            let cover = (p.grass_height_m / p.natural_height_m.max(1e-3)).clamp(0.0, 1.0);
            cell.growth = (cover * (1.0 - p.brown) - 1.0).clamp(-1.0, 0.0);
        });

        let remaining_kg: f32 = self
            .cells
            .iter()
            .map(|p| p.grass_height_m * cell_area * density)
            .sum();
        let mean_tip = if touched > 0 { tip_sum / touched as f32 } else { 0.0 };
        BiteReceipt::conserved(
            eater_id,
            target_id,
            FoodClass::GrassBlade,
            removed_kg,
            0.0,
            touched,
            remaining_kg,
        )
        .with_torn_tip(mean_tip)
    }

    /// Deposits excreted dung mass onto the ground patch using a soft radial falloff.
    /// Returns the exact mass accepted (kg), conserving total mass.
    pub fn deposit_dung(&mut self, center_xz: Vec2, radius_m: f32, mass_kg: f32) -> f32 {
        if !mass_kg.is_finite()
            || mass_kg <= 0.0
            || !radius_m.is_finite()
            || radius_m <= 0.0
            || !center_xz.is_finite()
        {
            return 0.0;
        }
        let cell_area = self.cell_m * self.cell_m;
        let mut weights = Vec::new();
        let mut w_sum = 0.0_f32;
        for z in 0..self.n[1] {
            for x in 0..self.n[0] {
                let d = self.center_of(x, z).distance(center_xz);
                if d <= radius_m {
                    let t = 1.0 - d / radius_m;
                    let w = t * t;
                    weights.push((z * self.n[0] + x, w));
                    w_sum += w;
                }
            }
        }
        if w_sum <= 0.0 {
            return 0.0;
        }
        for (idx, w) in weights {
            let share_kg = mass_kg * (w / w_sum);
            self.cells[idx].dung_kg_m2 += share_kg / cell_area;
        }
        self.total_dung_kg += mass_kg;
        mass_kg
    }
}
