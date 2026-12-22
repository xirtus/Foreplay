// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Runtime consumer for authored `foreplay_ir::shore_recipe::ShoreRecipe`.
//!
//! The IR recipe is durable authoring intent. This module is the bounded
//! conversation into the S0 terrain field: it validates the recipe, checks
//! that its domain rect/resolution fit the shoreline contact grid, and maps
//! the authoring controls onto concrete [`ShoreContactConfig`] and
//! [`ShoreFoamConfig`] values plus a small [`ShoreRuntimeTuning`] struct.
//! It never solves water, never mutates a Neptune sample and never reads the
//! editor: a caller supplies the bed and later the per-cell forcing.
//!
//! # Mapping (all controls are bounded by `ShoreRecipe::validate`)
//!
//! `b = wetting_bias`, `f = film_bias`, `p = pore_bias`,
//! `s = foam.source`, `d = foam.density_bias`, `a = foam.film_adhesion`,
//! `g = foam.aging_s`.
//!
//! | Recipe control | Runtime field | Exact mapping |
//! |---|---|---|
//! | `wetting_bias` | `coverage_depth_m` | `0.018 * (1.5 - b)` m |
//! | `wetting_bias` | `film_fill_per_s`, `pore_fill_per_s` | `fill_gain = 0.5 + b`; baseline rates `12.0`/`1.4` × `fill_gain` |
//! | `film_bias` | `film_drain_per_s` | `0.55 * (1 + 1.5 * (f - 0.35)) / film_retention_scale` |
//! | `pore_bias` | `pore_drain_per_s` | `0.04 * (1 + 1.5 * (p - 0.25)) / pore_retention_scale` |
//! | `foam.source` | `strand_fraction` | `clamp(0.62 + 0.6 * (s - 0.45), 0, 1)` |
//! | `foam.density_bias` | `max_density` | `0.75 + d` |
//! | `foam.film_adhesion` | `wet_resuspend_per_s` | `3.0 * (1.5 - a)` |
//! | `foam.aging_s` | `dry_decay_base_per_s`, `dry_decay_thickness_per_s`, `max_age_s` | `m = clamp(6 / g, 0.25, 4)`; `0.012 * m`, `0.055 * m`; `clamp(g * 40, 1, 3600)` s |
//! | `foam.seed` | `ShoreContactConfig::seed`, `ShoreRuntimeTuning::foam_seed` | used directly (one deterministic seed for patch bias and foam) |
//! | `sediment.packing_strength` | `packed_pore_floor` | `clamp(0.2 + 0.3 * (packing_strength - 0.35), 0, 0.9)`; `0.0` when packing is disabled |
//! | `enabled.film`, `enabled.pores` | `ShoreRuntimeTuning::enabled` | host gate; the application clears that lane after each step (and on init) because the contact field law itself has no per-lane enable switch |
//! | `enabled.foam` | `ShoreRuntimeTuning::enabled` | host gate; `strand_fraction` is forced to `0.0` so a stray call cannot strand foam |
//! | `enabled.packing` | `packed_pore_floor` | `0.0`; host may still set the placeholder but it has no drying floor |
//! | `enabled.erosion` | `ShoreRuntimeTuning::enabled` | carried for the host; this field has no erosion channel |
//!
//! Constant field values (patch amplitude, height drying scale, capillary
//! range, head relaxation/rise, foam minimum density) keep the tuned S0
//! defaults. The default recipe is the documented baseline: it reproduces the
//! tuned S0 `ShoreContactConfig`/`ShoreFoamConfig` values exactly **except**
//! `origin_m` (recipe bounds: `[-24, -16]`; the legacy
//! `ShoreContactConfig::default()` uses `[-24, -24]`) and `seed`
//! (`recipe.foam.seed == 1`; the legacy default seed is `0x5348_4F52_4543_4F4E`).
//! Both differences are deliberate: the recipe bounds/resolution own the
//! support and the single recipe seed owns deterministic patch choice.

use foreplay_ir::shore_recipe::{ShoreEnabledFlags, ShoreInspection, ShoreRecipe};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::shore_contact::{
    SHORE_CONTACT_MAX_CELLS, SHORE_CONTACT_MAX_DIMENSION, ShoreContactConfig, ShoreContactError,
    ShoreContactField, ShoreFoamConfig, ShoreFoamField, WetForcing,
};

// S0 tuned baselines from `ShoreContactConfig::default()` / `ShoreFoamConfig::default()`.
const BASE_COVERAGE_DEPTH_M: f32 = 0.018;
const BASE_FILM_FILL_PER_S: f32 = 12.0;
const BASE_FILM_DRAIN_PER_S: f32 = 0.55;
const BASE_PORE_FILL_PER_S: f32 = 1.4;
const BASE_PORE_DRAIN_PER_S: f32 = 0.04;
const BASE_PATCH_AMPLITUDE: f32 = 0.8;
const BASE_HEIGHT_DRY_SCALE: f32 = 0.9;
const BASE_CAPILLARY_RANGE_M: f32 = 0.2;
const BASE_HEAD_RELAX_S: f32 = 20.0;
const BASE_MAX_HEAD_RISE_M: f32 = 1.0;
const BASE_PACKED_PORE_FLOOR: f32 = 0.2;

const BASE_STRAND_FRACTION: f32 = 0.62;
const BASE_FOAM_MIN_DENSITY: f32 = 0.02;
const BASE_DRY_DECAY_BASE_PER_S: f32 = 0.012;
const BASE_DRY_DECAY_THICKNESS_PER_S: f32 = 0.055;
const BASE_WET_RESUSPEND_PER_S: f32 = 3.0;
const BASE_FOAM_MAX_DENSITY: f32 = 1.0;
const BASE_FOAM_MAX_AGE_S: f32 = 240.0;

/// Default authoring values used as the neutral point of the puffier
/// controls (see the module mapping table).
const NEUTRAL_FILM_BIAS: f32 = 0.35;
const NEUTRAL_PORE_BIAS: f32 = 0.25;
const NEUTRAL_FOAM_SOURCE: f32 = 0.45;
const NEUTRAL_FOAM_AGING_S: f32 = 6.0;
const NEUTRAL_PACKING_STRENGTH: f32 = 0.35;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum ShoreRecipeRuntimeError {
    #[error("invalid shore recipe: {0}")]
    InvalidRecipe(String),
    #[error(
        "shore recipe grid {width}x{height} is not supported by the shore contact field \
         (max {SHORE_CONTACT_MAX_DIMENSION} per axis, {SHORE_CONTACT_MAX_CELLS} cells)"
    )]
    UnsupportedGrid { width: usize, height: usize },
    #[error(
        "shore recipe cells must be square to map to ShoreContactConfig (x={x_m} m, z={z_m} m)"
    )]
    NonSquareCells { x_m: f32, z_m: f32 },
    #[error(
        "shore recipe cell size {cell_size_m} m is outside the shore contact field range 0.05..=4.0 m"
    )]
    UnsupportedCellSize { cell_size_m: f32 },
    #[error("shore contact field: {0}")]
    Contact(#[from] ShoreContactError),
    #[error("shore inspection sample is invalid: {0}")]
    InvalidInspection(String),
    #[error("a caller-supplied non-empty shore inspection source label is required")]
    MissingInspectionSource,
}

/// Authoring controls the host still needs after the configs are built:
/// wetting/foam biases, the deterministic seed and the enabled-lane flags.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreRuntimeTuning {
    pub wetting_bias: f32,
    pub film_bias: f32,
    pub pore_bias: f32,
    pub foam_seed: u64,
    pub foam_source: f32,
    pub foam_density_bias: f32,
    pub film_adhesion: f32,
    pub foam_aging_s: f32,
    pub packing_strength: f32,
    pub erosion_strength: f32,
    pub enabled: ShoreEnabledFlags,
}

/// A validated recipe translated into the exact concrete terrain configs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreRuntimeRecipe {
    pub recipe_revision: u64,
    /// `ShoreRecipe::stable_hash_hex()` of the authored recipe.
    pub recipe_hash: String,
    pub contact: ShoreContactConfig,
    pub foam: ShoreFoamConfig,
    pub tuning: ShoreRuntimeTuning,
}

/// Deterministic receipt for an applied recipe. The hashes are also the
/// evidence anchors a harness can record without copying any field arrays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreRecipeReceipt {
    pub recipe_revision: u64,
    pub recipe_hash: String,
    pub runtime_hash: String,
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub origin_m: [f32; 2],
    pub contact_revision: u32,
    pub foam_revision: u32,
    pub contact_state_hash: String,
    pub foam_state_hash: String,
    /// FNV-1a over recipe hash, runtime hash and both field state hashes.
    pub state_hash: String,
}

/// Initialized fields plus the receipt of applying the recipe to a bed.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreRecipeApplication {
    pub runtime: ShoreRuntimeRecipe,
    pub contact: ShoreContactField,
    pub foam: ShoreFoamField,
    pub receipt: ShoreRecipeReceipt,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a_64(bytes))
}

impl ShoreRuntimeRecipe {
    /// Validates the recipe and maps it onto the shoreline contact and foam
    /// configs. Bounds and resolution must describe a square-cell grid that
    /// fits `ShoreContactField`; otherwise the recipe is refused, never clamped.
    pub fn from_recipe(recipe: &ShoreRecipe) -> Result<Self, ShoreRecipeRuntimeError> {
        recipe
            .validate()
            .map_err(ShoreRecipeRuntimeError::InvalidRecipe)?;

        let width = usize::from(recipe.resolution[0]);
        let height = usize::from(recipe.resolution[1]);
        if width > SHORE_CONTACT_MAX_DIMENSION
            || height > SHORE_CONTACT_MAX_DIMENSION
            || width.saturating_mul(height) > SHORE_CONTACT_MAX_CELLS
        {
            return Err(ShoreRecipeRuntimeError::UnsupportedGrid { width, height });
        }

        let [cell_x_m, cell_z_m] = recipe.cell_size_xz_m();
        if (cell_x_m - cell_z_m).abs() > 1.0e-5 {
            return Err(ShoreRecipeRuntimeError::NonSquareCells {
                x_m: cell_x_m,
                z_m: cell_z_m,
            });
        }
        if !(0.05..=4.0).contains(&cell_x_m) {
            return Err(ShoreRecipeRuntimeError::UnsupportedCellSize {
                cell_size_m: cell_x_m,
            });
        }

        let fill_gain = 0.5 + recipe.wet.wetting_bias;
        let film_drain_gain = 1.0 + 1.5 * (recipe.wet.film_bias - NEUTRAL_FILM_BIAS);
        let pore_drain_gain = 1.0 + 1.5 * (recipe.wet.pore_bias - NEUTRAL_PORE_BIAS);
        let packed_pore_floor = if recipe.enabled.packing {
            (BASE_PACKED_PORE_FLOOR
                + 0.3 * (recipe.sediment.packing_strength - NEUTRAL_PACKING_STRENGTH))
                .clamp(0.0, 0.9)
        } else {
            0.0
        };

        let contact = ShoreContactConfig {
            width,
            height,
            cell_size_m: cell_x_m,
            origin_m: recipe.bounds_min_xz_m,
            sea_level_m: 0.0,
            // One recipe seed owns both deterministic patch bias and foam identity.
            seed: recipe.foam.seed,
            coverage_depth_m: BASE_COVERAGE_DEPTH_M * (1.5 - recipe.wet.wetting_bias),
            film_fill_per_s: BASE_FILM_FILL_PER_S * fill_gain,
            film_drain_per_s: BASE_FILM_DRAIN_PER_S * film_drain_gain
                / recipe.wet.film_retention_scale,
            pore_fill_per_s: BASE_PORE_FILL_PER_S * fill_gain,
            pore_drain_per_s: BASE_PORE_DRAIN_PER_S * pore_drain_gain
                / recipe.wet.pore_retention_scale,
            patch_amplitude: BASE_PATCH_AMPLITUDE,
            height_dry_scale: BASE_HEIGHT_DRY_SCALE,
            capillary_range_m: BASE_CAPILLARY_RANGE_M,
            head_relax_s: BASE_HEAD_RELAX_S,
            max_head_rise_m: BASE_MAX_HEAD_RISE_M,
            packed_pore_floor,
        };
        contact
            .validate()
            .map_err(ShoreRecipeRuntimeError::Contact)?;

        let decay_multiplier = (NEUTRAL_FOAM_AGING_S / recipe.foam.aging_s).clamp(0.25, 4.0);
        let strand_fraction = if recipe.enabled.foam {
            (BASE_STRAND_FRACTION + 0.6 * (recipe.foam.source - NEUTRAL_FOAM_SOURCE))
                .clamp(0.0, 1.0)
        } else {
            // Enabled lane off: even a direct foam call must not strand residue.
            0.0
        };
        let foam = ShoreFoamConfig {
            strand_fraction,
            min_density: BASE_FOAM_MIN_DENSITY,
            dry_decay_base_per_s: BASE_DRY_DECAY_BASE_PER_S * decay_multiplier,
            dry_decay_thickness_per_s: BASE_DRY_DECAY_THICKNESS_PER_S * decay_multiplier,
            wet_resuspend_per_s: BASE_WET_RESUSPEND_PER_S * (1.5 - recipe.foam.film_adhesion),
            max_density: BASE_FOAM_MAX_DENSITY - 0.25 + recipe.foam.density_bias,
            max_age_s: (recipe.foam.aging_s * (BASE_FOAM_MAX_AGE_S / NEUTRAL_FOAM_AGING_S))
                .clamp(1.0, 3600.0),
        };
        foam.validate().map_err(ShoreRecipeRuntimeError::Contact)?;

        let tuning = ShoreRuntimeTuning {
            wetting_bias: recipe.wet.wetting_bias,
            film_bias: recipe.wet.film_bias,
            pore_bias: recipe.wet.pore_bias,
            foam_seed: recipe.foam.seed,
            foam_source: recipe.foam.source,
            foam_density_bias: recipe.foam.density_bias,
            film_adhesion: recipe.foam.film_adhesion,
            foam_aging_s: recipe.foam.aging_s,
            packing_strength: recipe.sediment.packing_strength,
            erosion_strength: recipe.sediment.erosion_strength,
            enabled: recipe.enabled.clone(),
        };
        let recipe_hash = recipe
            .stable_hash_hex()
            .map_err(ShoreRecipeRuntimeError::InvalidRecipe)?;

        Ok(Self {
            recipe_revision: recipe.revision,
            recipe_hash,
            contact,
            foam,
            tuning,
        })
    }

    /// Deterministic FNV-1a digest of this exact mapped runtime payload.
    pub fn runtime_hash_hex(&self) -> String {
        let json = serde_json::to_string(self)
            .expect("ShoreRuntimeRecipe contains only finite validated values");
        fnv1a_hex(json.as_bytes())
    }

    /// True when `config` has the same bounds/resolution as this mapping.
    /// The contact field itself only keeps its config; use this before
    /// reusing a live field after an authoring edit.
    pub fn matches_contact_config(&self, config: &ShoreContactConfig) -> bool {
        config.width == self.contact.width
            && config.height == self.contact.height
            && config.cell_size_m == self.contact.cell_size_m
            && config.origin_m == self.contact.origin_m
    }

    /// Receipt over the current field state (recompute after host steps).
    pub fn receipt(
        &self,
        contact: &ShoreContactField,
        foam: &ShoreFoamField,
    ) -> ShoreRecipeReceipt {
        let runtime_hash = self.runtime_hash_hex();
        let contact_state_hash = contact.state_hash_hex();
        let foam_state_hash = format!("{:016x}", foam.state_hash());
        let mut material = Vec::with_capacity(
            self.recipe_hash.len()
                + runtime_hash.len()
                + contact_state_hash.len()
                + foam_state_hash.len()
                + 3,
        );
        material.extend_from_slice(self.recipe_hash.as_bytes());
        material.push(b'|');
        material.extend_from_slice(runtime_hash.as_bytes());
        material.push(b'|');
        material.extend_from_slice(contact_state_hash.as_bytes());
        material.push(b'|');
        material.extend_from_slice(foam_state_hash.as_bytes());
        ShoreRecipeReceipt {
            recipe_revision: self.recipe_revision,
            recipe_hash: self.recipe_hash.clone(),
            runtime_hash,
            width: contact.width(),
            height: contact.height(),
            cell_size_m: contact.config().cell_size_m,
            origin_m: contact.config().origin_m,
            contact_revision: contact.revision(),
            foam_revision: foam.revision(),
            contact_state_hash,
            foam_state_hash,
            state_hash: fnv1a_hex(&material),
        }
    }

    /// Instantiates fresh, initially-dry contact and foam fields for `bed_m`
    /// (row-major, `width * height` samples in metres) and returns the receipt.
    pub fn apply(&self, bed_m: &[f32]) -> Result<ShoreRecipeApplication, ShoreRecipeRuntimeError> {
        // A deserialized runtime is re-validated before it can touch a field.
        self.contact.validate()?;
        self.foam.validate()?;
        let contact = ShoreContactField::new(self.contact, bed_m)?;
        let foam = ShoreFoamField::new(self.contact.width, self.contact.height, self.foam)?;
        let receipt = self.receipt(&contact, &foam);
        let mut application = ShoreRecipeApplication {
            runtime: self.clone(),
            contact,
            foam,
            receipt,
        };
        application.enforce_enabled_lanes()?;
        application.refresh_receipt();
        Ok(application)
    }
}

impl ShoreRecipeApplication {
    /// Recomputes the receipt from the current concrete field state.
    pub fn refresh_receipt(&mut self) {
        self.receipt = self.runtime.receipt(&self.contact, &self.foam);
    }

    /// The contact field law has no per-lane switch. When the recipe disables
    /// film or pores, clear that lane after each step (and at init) so a
    /// disabled lane can never hold state.
    fn enforce_enabled_lanes(&mut self) -> Result<(), ShoreContactError> {
        let enabled = self.runtime.tuning.enabled.clone();
        if enabled.film && enabled.pores {
            return Ok(());
        }
        let mut snapshot = self.contact.snapshot();
        if !enabled.film {
            snapshot.film.fill(0.0);
        }
        if !enabled.pores {
            snapshot.pore.fill(0.0);
        }
        self.contact = ShoreContactField::restore(snapshot)?;
        Ok(())
    }

    /// Advance the contact field one bounded step with the host's solved
    /// Neptune forcing, then enforce the recipe's enabled lanes.
    pub fn step_contact<F>(&mut self, dt: f32, forcing: F) -> Result<(), ShoreContactError>
    where
        F: FnMut(usize) -> WetForcing,
    {
        self.contact.step(dt, forcing)?;
        self.enforce_enabled_lanes()?;
        self.refresh_receipt();
        Ok(())
    }

    /// Advance one stranded-foam cell only when the recipe's foam lane is on.
    /// A disabled foam lane deposits nothing and leaves the residue untouched.
    pub fn apply_foam(
        &mut self,
        index: usize,
        dt: f32,
        wet: bool,
        deposited: f32,
    ) -> Result<f32, ShoreContactError> {
        if !self.runtime.tuning.enabled.foam {
            return Ok(0.0);
        }
        let lifted = self.foam.apply(index, dt, wet, deposited)?;
        self.refresh_receipt();
        Ok(lifted)
    }
}

/// Validate and apply a recipe to a caller-supplied bed in one call.
pub fn apply_recipe_to_runtime(
    recipe: &ShoreRecipe,
    bed_m: &[f32],
) -> Result<ShoreRecipeApplication, ShoreRecipeRuntimeError> {
    ShoreRuntimeRecipe::from_recipe(recipe)?.apply(bed_m)
}

/// Raw per-point runtime samples used to build a read-only builder snapshot.
/// A caller (Surf Cove, harness, capture replay) fills these after querying
/// the shared Neptune/terrain authorities; this struct invents no values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreInspectionSample {
    pub domain_id: String,
    pub tick: u64,
    /// Revision of the persistent field that produced these values.
    pub revision: u64,
    pub depth_m: f32,
    /// Water-table estimate on the same datum, metres.
    pub water_table_m: f32,
    pub flow_speed_mps: f32,
    pub breaking: f32,
    pub film: f32,
    pub pore: f32,
    pub foam_density: f32,
    pub foam_age_s: f32,
    pub packing: f32,
}

/// Inspection plus the caller-supplied provenance. `source` is never guessed
/// or overwritten here; the builder renders it verbatim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreInspectionReport {
    pub source: String,
    pub tick: u64,
    pub inspection: ShoreInspection,
}

/// Build a validated `ShoreInspection` from runtime samples. The caller must
/// supply an accurate, non-empty `source` label (for example
/// `"Surf Cove read-only adapter at tick 1234"`); this helper adds no claim of
/// liveness. Out-of-range or non-finite samples are refused by the IR schema.
pub fn shore_inspection_from_runtime(
    source: impl Into<String>,
    sample: &ShoreInspectionSample,
) -> Result<ShoreInspectionReport, ShoreRecipeRuntimeError> {
    let source = source.into();
    if source.trim().is_empty() {
        return Err(ShoreRecipeRuntimeError::MissingInspectionSource);
    }
    let inspection = ShoreInspection {
        domain_id: sample.domain_id.clone(),
        revision: sample.revision,
        depth_m: sample.depth_m,
        water_table_m: sample.water_table_m,
        flow_speed_mps: sample.flow_speed_mps,
        breaking: sample.breaking,
        film: sample.film,
        pore: sample.pore,
        foam_density: sample.foam_density,
        foam_age_s: sample.foam_age_s,
        packing: sample.packing,
    };
    inspection
        .validate()
        .map_err(ShoreRecipeRuntimeError::InvalidInspection)?;
    Ok(ShoreInspectionReport {
        source,
        tick: sample.tick,
        inspection,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::shore_recipe::{ShoreEnabledFlags, ShoreFoamControls, ShoreWetControls};

    const BED_ORIGIN_X: f32 = -24.0;
    const BED_ORIGIN_Z: f32 = -16.0;

    fn bed_for(recipe: &ShoreRecipe) -> Vec<f32> {
        vec![0.0; recipe.cell_count() as usize]
    }

    fn wet_forcing(_: usize) -> WetForcing {
        WetForcing {
            depth_m: 0.05,
            speed_mps: 0.4,
            blocked: false,
        }
    }

    #[test]
    fn default_recipe_maps_to_documented_s0_baseline() {
        let recipe = ShoreRecipe::default();
        let runtime = ShoreRuntimeRecipe::from_recipe(&recipe).unwrap();

        let mut expected_contact = ShoreContactConfig::default();
        expected_contact.origin_m = [BED_ORIGIN_X, BED_ORIGIN_Z];
        expected_contact.seed = recipe.foam.seed;
        assert_eq!(runtime.contact, expected_contact);
        assert_eq!(runtime.foam, ShoreFoamConfig::default());
        assert_eq!(runtime.tuning.enabled, recipe.enabled);
        assert_eq!(runtime.tuning.wetting_bias, recipe.wet.wetting_bias);
        assert_eq!(runtime.tuning.foam_seed, recipe.foam.seed);
        assert_eq!(runtime.recipe_revision, recipe.revision);
        assert_eq!(runtime.recipe_hash, recipe.stable_hash_hex().unwrap());

        // The only deliberate deviations from the legacy defaults are the
        // recipe-owned bounds origin and seed.
        let legacy = ShoreContactConfig::default();
        assert_ne!(runtime.contact.origin_m, legacy.origin_m);
        assert_ne!(runtime.contact.seed, legacy.seed);
        assert!(runtime.matches_contact_config(&runtime.contact));
        let mut shifted = runtime.contact;
        shifted.origin_m[1] += 0.4;
        assert!(!runtime.matches_contact_config(&shifted));

        let bed = bed_for(&recipe);
        let application = apply_recipe_to_runtime(&recipe, &bed).unwrap();
        assert_eq!(application.contact.config(), &runtime.contact);
        assert_eq!(application.foam.width(), 120);
        assert_eq!(application.foam.height(), 80);
        assert_eq!(application.contact.config().cell_count(), 9_600);
        assert_eq!(application.receipt.recipe_revision, 1);
        assert_eq!(application.receipt.recipe_hash, runtime.recipe_hash);
        assert_eq!(application.receipt.runtime_hash, runtime.runtime_hash_hex());
        assert_eq!(application.contact.tick(), 0);
        assert!(application.contact.film().iter().all(|&value| value == 0.0));
    }

    #[test]
    fn changed_sliders_change_configs_and_field_behaviour() {
        let base = ShoreRecipe::default();
        let base_rt = ShoreRuntimeRecipe::from_recipe(&base).unwrap();

        let wet = ShoreRecipe {
            wet: ShoreWetControls {
                wetting_bias: 0.9,
                ..base.wet.clone()
            },
            ..base.clone()
        };
        let dry = ShoreRecipe {
            wet: ShoreWetControls {
                wetting_bias: 0.1,
                ..base.wet.clone()
            },
            ..base.clone()
        };
        let wet_rt = ShoreRuntimeRecipe::from_recipe(&wet).unwrap();
        let dry_rt = ShoreRuntimeRecipe::from_recipe(&dry).unwrap();
        assert!(wet_rt.contact.coverage_depth_m < base_rt.contact.coverage_depth_m);
        assert!(dry_rt.contact.coverage_depth_m > base_rt.contact.coverage_depth_m);
        assert!(wet_rt.contact.film_fill_per_s > base_rt.contact.film_fill_per_s);
        assert!(wet_rt.contact.pore_fill_per_s > base_rt.contact.pore_fill_per_s);
        assert!(dry_rt.contact.pore_fill_per_s < base_rt.contact.pore_fill_per_s);

        let mut wet_app = apply_recipe_to_runtime(&wet, &bed_for(&wet)).unwrap();
        let mut dry_app = apply_recipe_to_runtime(&dry, &bed_for(&dry)).unwrap();
        wet_app.step_contact(0.1, wet_forcing).unwrap();
        dry_app.step_contact(0.1, wet_forcing).unwrap();
        assert_eq!(
            wet_app.contact.config().width,
            dry_app.contact.config().width
        );
        assert!(wet_app.contact.film()[0] > dry_app.contact.film()[0]);
        assert!(wet_app.contact.pore()[0] > dry_app.contact.pore()[0]);
        assert_ne!(wet_app.receipt.state_hash, dry_app.receipt.state_hash);

        let film_drain_hi = ShoreRecipe {
            wet: ShoreWetControls {
                film_bias: 1.0,
                ..base.wet.clone()
            },
            ..base.clone()
        };
        let hi = ShoreRuntimeRecipe::from_recipe(&film_drain_hi).unwrap();
        assert!(hi.contact.film_drain_per_s > base_rt.contact.film_drain_per_s);

        let retained = ShoreRecipe {
            wet: ShoreWetControls {
                film_retention_scale: 4.0,
                pore_retention_scale: 4.0,
                ..base.wet.clone()
            },
            ..base.clone()
        };
        let retained_rt = ShoreRuntimeRecipe::from_recipe(&retained).unwrap();
        assert!(retained_rt.contact.film_drain_per_s < base_rt.contact.film_drain_per_s);
        assert!(retained_rt.contact.pore_drain_per_s < base_rt.contact.pore_drain_per_s);

        // Field behaviour: the same initial wetness drains faster with a
        // higher film_bias than with the baseline bias.
        let mut base_app = apply_recipe_to_runtime(&base, &bed_for(&base)).unwrap();
        let mut hi_app = apply_recipe_to_runtime(&film_drain_hi, &bed_for(&film_drain_hi)).unwrap();
        base_app.contact.apply_wet_pulse(0, 1.0, 1.0, 0).unwrap();
        hi_app.contact.apply_wet_pulse(0, 1.0, 1.0, 0).unwrap();
        base_app
            .step_contact(0.5, |_| WetForcing::default())
            .unwrap();
        hi_app.step_contact(0.5, |_| WetForcing::default()).unwrap();
        assert!(hi_app.contact.film()[0] < base_app.contact.film()[0]);

        // Foam mapping: source -> strand fraction; aging -> decay/max age;
        // density_bias -> capacity; adhesion -> resuspension rate.
        let foam_recipe = ShoreRecipe {
            foam: ShoreFoamControls {
                source: 0.9,
                density_bias: 0.9,
                film_adhesion: 0.0,
                aging_s: 0.5,
                ..base.foam.clone()
            },
            ..base.clone()
        };
        let foam_rt = ShoreRuntimeRecipe::from_recipe(&foam_recipe).unwrap();
        assert!(foam_rt.foam.strand_fraction > base_rt.foam.strand_fraction);
        assert!(foam_rt.foam.max_density > base_rt.foam.max_density);
        assert!(foam_rt.foam.wet_resuspend_per_s > base_rt.foam.wet_resuspend_per_s);
        assert!(foam_rt.foam.max_age_s < base_rt.foam.max_age_s);
        assert!(foam_rt.foam.dry_decay_thickness_per_s > base_rt.foam.dry_decay_thickness_per_s);

        // Changed foam_aging_s shortens the residue lifetime in the field.
        let mut base_foam = apply_recipe_to_runtime(&base, &bed_for(&base)).unwrap();
        let mut fast_foam = apply_recipe_to_runtime(&foam_recipe, &bed_for(&foam_recipe)).unwrap();
        base_foam.apply_foam(0, 1.0, false, 0.5).unwrap();
        fast_foam.apply_foam(0, 1.0, false, 0.5).unwrap();
        assert!(fast_foam.foam.density()[0] < base_foam.foam.density()[0]);
    }

    #[test]
    fn unsupported_resolution_bounds_and_bed_are_refused() {
        let base = ShoreRecipe::default();

        let mut non_square = base.clone();
        non_square.resolution = [100, 80]; // 0.48 m x 0.40 m
        assert!(matches!(
            ShoreRuntimeRecipe::from_recipe(&non_square),
            Err(ShoreRecipeRuntimeError::NonSquareCells { .. })
        ));

        let mut too_many_cells = base.clone();
        too_many_cells.resolution = [512, 256];
        too_many_cells.bounds_min_xz_m = [0.0, 0.0];
        too_many_cells.bounds_max_xz_m = [204.8, 102.4];
        assert!(too_many_cells.validate().is_ok());
        assert!(matches!(
            ShoreRuntimeRecipe::from_recipe(&too_many_cells),
            Err(ShoreRecipeRuntimeError::UnsupportedGrid { .. })
        ));

        let mut too_coarse = base.clone();
        too_coarse.bounds_min_xz_m = [0.0, 0.0];
        too_coarse.bounds_max_xz_m = [600.0, 400.0]; // 5 m cells
        assert!(too_coarse.validate().is_ok());
        assert!(matches!(
            ShoreRuntimeRecipe::from_recipe(&too_coarse),
            Err(ShoreRecipeRuntimeError::UnsupportedCellSize { .. })
        ));

        let mut invalid = base.clone();
        invalid.wet.wetting_bias = 7.0;
        assert!(matches!(
            ShoreRuntimeRecipe::from_recipe(&invalid),
            Err(ShoreRecipeRuntimeError::InvalidRecipe(_))
        ));

        let short_bed = [0.0; 8];
        assert!(matches!(
            apply_recipe_to_runtime(&base, &short_bed),
            Err(ShoreRecipeRuntimeError::Contact(
                ShoreContactError::LengthMismatch { .. }
            ))
        ));
    }

    #[test]
    fn enabled_flags_turn_lanes_off_without_touching_other_lanes() {
        let base = ShoreRecipe::default();
        let no_film = ShoreRecipe {
            enabled: ShoreEnabledFlags {
                film: false,
                ..base.enabled.clone()
            },
            ..base.clone()
        };
        let mut app = apply_recipe_to_runtime(&no_film, &bed_for(&no_film)).unwrap();
        for _ in 0..8 {
            app.step_contact(0.1, wet_forcing).unwrap();
        }
        assert!(app.contact.film().iter().all(|&value| value == 0.0));
        assert!(app.contact.pore().iter().any(|&value| value > 0.0));

        let no_pores = ShoreRecipe {
            enabled: ShoreEnabledFlags {
                pores: false,
                ..base.enabled.clone()
            },
            ..base.clone()
        };
        let mut app = apply_recipe_to_runtime(&no_pores, &bed_for(&no_pores)).unwrap();
        for _ in 0..8 {
            app.step_contact(0.1, wet_forcing).unwrap();
        }
        assert!(app.contact.pore().iter().all(|&value| value == 0.0));
        assert!(app.contact.film().iter().any(|&value| value > 0.0));

        let no_foam = ShoreRecipe {
            enabled: ShoreEnabledFlags {
                foam: false,
                ..base.enabled.clone()
            },
            ..base.clone()
        };
        let no_foam_rt = ShoreRuntimeRecipe::from_recipe(&no_foam).unwrap();
        assert_eq!(no_foam_rt.foam.strand_fraction, 0.0);
        let mut app = apply_recipe_to_runtime(&no_foam, &bed_for(&no_foam)).unwrap();
        assert_eq!(app.apply_foam(0, 1.0, false, 0.5).unwrap(), 0.0);
        assert_eq!(app.foam.total_density(), 0.0);

        let enabled_app = apply_recipe_to_runtime(&base, &bed_for(&base)).unwrap();
        assert_eq!(enabled_app.runtime.foam.strand_fraction, 0.62);
        assert!(enabled_app.runtime.contact.packed_pore_floor > 0.0);

        let no_packing = ShoreRecipe {
            enabled: ShoreEnabledFlags {
                packing: false,
                ..base.enabled.clone()
            },
            ..base.clone()
        };
        let no_packing_rt = ShoreRuntimeRecipe::from_recipe(&no_packing).unwrap();
        assert_eq!(no_packing_rt.contact.packed_pore_floor, 0.0);

        let more_packing = ShoreRecipe {
            sediment: foreplay_ir::shore_recipe::ShoreSedimentControls {
                packing_strength: 0.9,
                ..base.sediment.clone()
            },
            ..base.clone()
        };
        let more_packing_rt = ShoreRuntimeRecipe::from_recipe(&more_packing).unwrap();
        assert!(more_packing_rt.contact.packed_pore_floor > 0.2);

        let with_foam = {
            let mut app = apply_recipe_to_runtime(&base, &bed_for(&base)).unwrap();
            assert!(app.apply_foam(0, 1.0, false, 25.0).unwrap() == 0.0);
            assert!(app.foam.density()[0] > 0.0);
            app
        };
        assert!(with_foam.foam.total_density() > 0.0);
        assert_ne!(with_foam.receipt.state_hash, enabled_app.receipt.state_hash);
    }

    #[test]
    fn runtime_recipe_receipt_and_inspection_roundtrip_serde() {
        let recipe = ShoreRecipe::default();
        let runtime = ShoreRuntimeRecipe::from_recipe(&recipe).unwrap();
        let json = serde_json::to_string(&runtime).unwrap();
        let decoded: ShoreRuntimeRecipe = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, runtime);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), json);
        assert_eq!(decoded.runtime_hash_hex(), runtime.runtime_hash_hex());

        let bed = bed_for(&recipe);
        let application = apply_recipe_to_runtime(&recipe, &bed).unwrap();
        let receipt_json = serde_json::to_string(&application.receipt).unwrap();
        let receipt: ShoreRecipeReceipt = serde_json::from_str(&receipt_json).unwrap();
        assert_eq!(receipt, application.receipt);

        // Re-running is deterministic, and stepping moves the receipt hashes.
        let again = apply_recipe_to_runtime(&recipe, &bed).unwrap();
        assert_eq!(again.receipt, application.receipt);
        let mut stepped = application.clone();
        stepped.step_contact(0.1, wet_forcing).unwrap();
        assert_ne!(stepped.receipt.state_hash, application.receipt.state_hash);
        assert_ne!(
            stepped.receipt.contact_state_hash,
            application.receipt.contact_state_hash
        );
        assert!(stepped.receipt.contact_revision > application.receipt.contact_revision);

        // A revision bump changes the recipe hash (and therefore the receipt),
        // while the mapped configs stay identical.
        let revised = ShoreRecipe {
            revision: 2,
            ..recipe.clone()
        };
        let revised_rt = ShoreRuntimeRecipe::from_recipe(&revised).unwrap();
        assert_eq!(revised_rt.contact, runtime.contact);
        assert_ne!(revised_rt.recipe_hash, runtime.recipe_hash);
        assert_ne!(
            revised_rt.apply(&bed).unwrap().receipt.state_hash,
            application.receipt.state_hash
        );
    }

    #[test]
    fn inspection_producer_maps_runtime_samples_and_keeps_caller_source() {
        let sample = ShoreInspectionSample {
            domain_id: "surf-cove".into(),
            tick: 1234,
            revision: 17,
            depth_m: 0.62,
            water_table_m: -0.18,
            flow_speed_mps: 1.35,
            breaking: 0.68,
            film: 0.74,
            pore: 0.31,
            foam_density: 0.46,
            foam_age_s: 5.5,
            packing: 0.58,
        };
        let report =
            shore_inspection_from_runtime("Surf Cove test adapter, tick 1234", &sample).unwrap();
        assert_eq!(report.source, "Surf Cove test adapter, tick 1234");
        assert_eq!(report.tick, 1234);
        assert_eq!(report.inspection.domain_id, "surf-cove");
        assert_eq!(report.inspection.revision, 17);
        assert_eq!(report.inspection.depth_m, 0.62);
        assert_eq!(report.inspection.water_table_m, -0.18);
        assert_eq!(report.inspection.flow_speed_mps, 1.35);
        assert_eq!(report.inspection.breaking, 0.68);
        assert_eq!(report.inspection.film, 0.74);
        assert_eq!(report.inspection.pore, 0.31);
        assert_eq!(report.inspection.foam_density, 0.46);
        assert_eq!(report.inspection.foam_age_s, 5.5);
        assert_eq!(report.inspection.packing, 0.58);
        report.inspection.validate().unwrap();

        let json = serde_json::to_string(&report).unwrap();
        let decoded: ShoreInspectionReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, report);

        assert!(matches!(
            shore_inspection_from_runtime("   ", &sample),
            Err(ShoreRecipeRuntimeError::MissingInspectionSource)
        ));
        let mut bad = sample.clone();
        bad.breaking = 2.0;
        assert!(matches!(
            shore_inspection_from_runtime("test", &bad),
            Err(ShoreRecipeRuntimeError::InvalidInspection(_))
        ));
        bad = sample;
        bad.depth_m = f32::NAN;
        assert!(matches!(
            shore_inspection_from_runtime("test", &bad),
            Err(ShoreRecipeRuntimeError::InvalidInspection(_))
        ));
    }
}
