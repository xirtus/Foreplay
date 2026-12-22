// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persistent shoreline contact memory for the Neptune–Swash shoreline slice.
//!
//! Neptune remains the only water authority. This module stores the *history*
//! of the contact surface: a rapidly draining `film`, a slowly drying `pore`
//! reservoir, a bounded groundwater head, a stable per-cell patch bias and a
//! bounded packing placeholder. [`ShoreContactField::step`] consumes the
//! already-solved depth and speed of each cell; it never solves or mutates
//! water state.
//!
//! [`ShoreFoamField`] is the companion stranded-foam residue store. Wet foam
//! still lives in Neptune's `foam` buffer and is advected by the host's flow
//! sampling; this companion only owns the dry-sand residue, its age and its
//! thickness-dependent decay. It never injects mass into the water solver.
//!
//! Design notes (S0 seed values):
//! - The field covers the Surf Cove reach at the existing 0.40 m grid
//!   resolution (`120 × 80 = 9,600` cells) and is a dense typed CPU field.
//! - `film` is the fast surface layer: filled in a fraction of a tick by any
//!   coverage above `coverage_depth_m` and drained with `film_drain_per_s`.
//! - `pore` fills more slowly with depth and speed, then drains with
//!   `pore_drain_per_s` scaled by the per-cell patch bias and by height above
//!   the bounded groundwater head.
//! - The groundwater head is a bounded derived table: it starts at sea level,
//!   is pumped slowly toward the covered surface (bounded by
//!   `max_head_rise_m`) and relaxes back to sea level. It is an explicit
//!   estimate, not a solved aquifer; the assumption is part of the snapshot.
//! - `packing` is a placeholder in `0..=255` for the later T5 bed work. Packed
//!   cells keep a `packed_pore_floor` moisture floor while drying.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Largest field this module accepts (the Surf Cove slice uses 9,600 cells).
pub const SHORE_CONTACT_MAX_CELLS: usize = 65_536;
/// Largest single grid dimension accepted.
pub const SHORE_CONTACT_MAX_DIMENSION: usize = 1_024;

pub const SHORE_CONTACT_SNAPSHOT_VERSION: u32 = 1;
pub const SHORE_FOAM_SNAPSHOT_VERSION: u32 = 1;

/// S0 seed gates (proposed in the review, then frozen after the fixture test
/// below). Actual measured values are printed by the `shore_contact` tests and
/// by `fernbank_island --rocky-shore-verify`.
pub const S0_FILM_BELOW_AT_8S: f32 = 0.10;
pub const S0_PORE_ABOVE_AT_8S: f32 = 0.25;
pub const S0_FOOTPRINT_PORE_30S: f32 = 0.35;
/// The review's S0 acceptance gate uses the stricter 5 % (the T3 prose says
/// 15 %); this slice gates on the stricter number.
pub const S0_FOOTPRINT_PORE_180S: f32 = 0.05;
pub const S0_DRY_CONTROL_PORE_MAX: f32 = 0.05;
pub const S0_DRY_CONTROL_FILM_MAX: f32 = 0.01;
pub const S0_FOAM_TWO_CYCLES_MIN: f32 = 0.10;
pub const S0_FOAM_LATE_MAX: f32 = 0.02;
pub const S0_FOAM_LATE_AGE_S: f32 = 180.0;
pub const S0_FOAM_CYCLE_S: f32 = 5.6;

/// Errors returned by the shoreline contact field.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ShoreContactError {
    #[error("shore contact grid dimensions are invalid: {width}x{height}")]
    InvalidDimensions { width: usize, height: usize },
    #[error("shore contact data length mismatch: expected {expected}, got {got}")]
    LengthMismatch { expected: usize, got: usize },
    #[error("shore contact parameter `{0}` is invalid or out of range")]
    InvalidParameter(&'static str),
    #[error("shore contact data `{0}` contains a non-finite value")]
    NonFinite(&'static str),
    #[error("shore contact snapshot is invalid: {0}")]
    InvalidSnapshot(&'static str),
}

/// Tunable, validated configuration of a [`ShoreContactField`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreContactConfig {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub origin_m: [f32; 2],
    pub sea_level_m: f32,
    pub seed: u64,
    /// Depth (m) at and above which Neptune's sample counts as coverage.
    pub coverage_depth_m: f32,
    pub film_fill_per_s: f32,
    pub film_drain_per_s: f32,
    pub pore_fill_per_s: f32,
    pub pore_drain_per_s: f32,
    /// Per-cell drying bias amplitude, in `[0, 0.95]`.
    pub patch_amplitude: f32,
    /// Height-dependent drying multiplier: `1 + scale * height / range`.
    pub height_dry_scale: f32,
    pub capillary_range_m: f32,
    pub head_relax_s: f32,
    pub max_head_rise_m: f32,
    /// Pore moisture floor at packing value 255 (placeholder for T5).
    pub packed_pore_floor: f32,
}

impl Default for ShoreContactConfig {
    fn default() -> Self {
        // Tuned once by `s0_fixture_meets_seed_gates` on the fixture below and
        // recorded in the verify receipt. Do not retune per capture.
        Self {
            width: 120,
            height: 80,
            cell_size_m: 0.4,
            origin_m: [-24.0, -24.0],
            sea_level_m: 0.0,
            seed: 0x5348_4F52_4543_4F4E, // "SHORECON"
            coverage_depth_m: 0.018,
            film_fill_per_s: 12.0,
            film_drain_per_s: 0.55,
            pore_fill_per_s: 1.4,
            // Tuned once after the first fixture run measured 8.7 % of the
            // footprint above 0.15 at 180 s (the stricter S0 gate is < 5 %).
            pore_drain_per_s: 0.04,
            patch_amplitude: 0.8,
            height_dry_scale: 0.9,
            capillary_range_m: 0.2,
            head_relax_s: 20.0,
            max_head_rise_m: 1.0,
            packed_pore_floor: 0.2,
        }
    }
}

fn require_finite(value: f32, name: &'static str) -> Result<(), ShoreContactError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ShoreContactError::NonFinite(name))
    }
}

fn require_range(
    value: f32,
    low: f32,
    high: f32,
    name: &'static str,
) -> Result<(), ShoreContactError> {
    require_finite(value, name)?;
    if value < low || value > high {
        Err(ShoreContactError::InvalidParameter(name))
    } else {
        Ok(())
    }
}

impl ShoreContactConfig {
    /// Validate dimensions and every tunable. Non-finite or out-of-range
    /// values are rejected rather than silently clamped.
    pub fn validate(&self) -> Result<(), ShoreContactError> {
        if self.width == 0
            || self.height == 0
            || self.width > SHORE_CONTACT_MAX_DIMENSION
            || self.height > SHORE_CONTACT_MAX_DIMENSION
            || self.width.saturating_mul(self.height) > SHORE_CONTACT_MAX_CELLS
        {
            return Err(ShoreContactError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        require_range(self.cell_size_m, 0.05, 4.0, "cell_size_m")?;
        require_range(self.origin_m[0], -1.0e5, 1.0e5, "origin_m[0]")?;
        require_range(self.origin_m[1], -1.0e5, 1.0e5, "origin_m[1]")?;
        require_range(self.sea_level_m, -1_000.0, 1_000.0, "sea_level_m")?;
        require_range(self.coverage_depth_m, 0.0, 0.5, "coverage_depth_m")?;
        require_range(self.film_fill_per_s, 0.1, 100.0, "film_fill_per_s")?;
        require_range(self.film_drain_per_s, 0.01, 5.0, "film_drain_per_s")?;
        require_range(self.pore_fill_per_s, 0.05, 20.0, "pore_fill_per_s")?;
        require_range(self.pore_drain_per_s, 0.0005, 1.0, "pore_drain_per_s")?;
        require_range(self.patch_amplitude, 0.0, 0.95, "patch_amplitude")?;
        require_range(self.height_dry_scale, 0.0, 4.0, "height_dry_scale")?;
        require_range(self.capillary_range_m, 0.02, 2.0, "capillary_range_m")?;
        require_range(self.head_relax_s, 1.0, 600.0, "head_relax_s")?;
        require_range(self.max_head_rise_m, 0.0, 3.0, "max_head_rise_m")?;
        require_range(self.packed_pore_floor, 0.0, 0.9, "packed_pore_floor")?;
        Ok(())
    }

    pub fn cell_count(&self) -> usize {
        self.width.saturating_mul(self.height)
    }
}

/// One cell of forcing taken from Neptune's solved water sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WetForcing {
    /// Solved water depth at the cell centre, in metres.
    pub depth_m: f32,
    /// Depth-averaged speed (`|flux| / depth`) at the cell centre, in m/s.
    pub speed_mps: f32,
    /// Solid rock / blocked cell: never wetted by this field.
    pub blocked: bool,
}

/// Bilinearly sampled view of one contact point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShoreContactSample {
    pub film: f32,
    pub pore: f32,
    /// Legacy-compatible total wetness: the wetter of the two layers.
    pub total: f32,
    pub head_m: f32,
    /// Stable per-cell drying bias in `[-1, 1]`.
    pub patch: f32,
    /// Packing placeholder in `[0, 1]`.
    pub packing: f32,
}

impl ShoreContactSample {
    pub fn total_wetness(&self) -> f32 {
        self.total
    }
}

/// Actual bounded wetting added by [`ShoreContactField::apply_wet_pulse`].
///
/// The reported deltas are the amounts retained by the field after clamping to
/// `[0, 1]`; a pulse application never removes wetness.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShoreWetPulseDelta {
    pub film_added: f32,
    pub pore_added: f32,
}

/// Serde snapshot of a whole field. Self-contained and versioned: the bed,
/// configuration and state travel together.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreContactSnapshot {
    pub version: u32,
    pub config: ShoreContactConfig,
    pub tick: u32,
    pub revision: u32,
    pub bed_m: Vec<f32>,
    pub film: Vec<f32>,
    pub pore: Vec<f32>,
    pub head_m: Vec<f32>,
    /// Quantised stable patch bias, `-127..=127`.
    pub patch: Vec<i8>,
    pub packing: Vec<u8>,
}

/// Deterministic dense two-layer wetness memory for one support.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreContactField {
    config: ShoreContactConfig,
    tick: u32,
    revision: u32,
    bed_m: Vec<f32>,
    film: Vec<f32>,
    pore: Vec<f32>,
    head_m: Vec<f32>,
    patch: Vec<i8>,
    packing: Vec<u8>,
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = value;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Stable per-cell bias in `[-1, 1]`, derived only from the seed and index.
fn patch_bias(seed: u64, index: usize) -> f32 {
    let hashed = splitmix64(seed ^ splitmix64(index as u64));
    let unit = ((hashed >> 40) as u32) as f32 / 16_777_215.0;
    unit * 2.0 - 1.0
}

impl ShoreContactField {
    /// Allocate an initially dry field for a bed. Bed samples are in metres
    /// above the same sea level as the water solver.
    pub fn new(config: ShoreContactConfig, bed_m: &[f32]) -> Result<Self, ShoreContactError> {
        config.validate()?;
        let cells = config.cell_count();
        if bed_m.len() != cells {
            return Err(ShoreContactError::LengthMismatch {
                expected: cells,
                got: bed_m.len(),
            });
        }
        for &height in bed_m {
            require_finite(height, "bed_m")?;
        }
        let patch = (0..cells)
            .map(|index| {
                (patch_bias(config.seed, index) * 127.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8
            })
            .collect();
        Ok(Self {
            config,
            tick: 0,
            revision: 0,
            bed_m: bed_m.to_vec(),
            film: vec![0.0; cells],
            pore: vec![0.0; cells],
            head_m: vec![config.sea_level_m; cells],
            patch,
            packing: vec![0; cells],
        })
    }

    pub fn config(&self) -> &ShoreContactConfig {
        &self.config
    }

    pub fn width(&self) -> usize {
        self.config.width
    }

    pub fn height(&self) -> usize {
        self.config.height
    }

    pub fn cell_count(&self) -> usize {
        self.config.cell_count()
    }

    pub fn tick(&self) -> u32 {
        self.tick
    }

    pub fn revision(&self) -> u32 {
        self.revision
    }

    pub fn bed_m(&self) -> &[f32] {
        &self.bed_m
    }

    pub fn film(&self) -> &[f32] {
        &self.film
    }

    pub fn pore(&self) -> &[f32] {
        &self.pore
    }

    pub fn head_m(&self) -> &[f32] {
        &self.head_m
    }

    /// Quantised stable bias values (`-127..=127`).
    pub fn patch(&self) -> &[i8] {
        &self.patch
    }

    pub fn packing(&self) -> &[u8] {
        &self.packing
    }

    /// Placeholder for later bed work: 0 = loose, 255 = fully packed.
    pub fn set_packing(&mut self, index: usize, value: u8) -> Result<(), ShoreContactError> {
        if index >= self.cell_count() {
            return Err(ShoreContactError::InvalidParameter("packing index"));
        }
        self.packing[index] = value;
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    /// Add a bounded pulse contribution to one cell's film and pore layers.
    ///
    /// This is the consumer-side hook for an already-measured external water
    /// contact such as a waterfall or river outlet. It never reads or changes
    /// water state and never removes wetness. Both increments must be finite
    /// and non-negative; zero is allowed. Additions clamp so neither layer
    /// exceeds `1.0`, and the returned delta reports what was actually
    /// retained. `tick` must not move the field backwards; accepted calls
    /// stamp the supplied tick and bump the revision once.
    pub fn apply_wet_pulse(
        &mut self,
        index: usize,
        film_inc: f32,
        pore_inc: f32,
        tick: u32,
    ) -> Result<ShoreWetPulseDelta, ShoreContactError> {
        if index >= self.cell_count() {
            return Err(ShoreContactError::InvalidParameter("pulse index"));
        }
        if !film_inc.is_finite() {
            return Err(ShoreContactError::NonFinite("pulse film"));
        }
        if !pore_inc.is_finite() {
            return Err(ShoreContactError::NonFinite("pulse pore"));
        }
        if film_inc < 0.0 {
            return Err(ShoreContactError::InvalidParameter("pulse film"));
        }
        if pore_inc < 0.0 {
            return Err(ShoreContactError::InvalidParameter("pulse pore"));
        }
        if tick < self.tick {
            return Err(ShoreContactError::InvalidParameter("pulse tick"));
        }
        let film_added = film_inc.min((1.0 - self.film[index]).max(0.0));
        let pore_added = pore_inc.min((1.0 - self.pore[index]).max(0.0));
        self.film[index] = (self.film[index] + film_added).min(1.0);
        self.pore[index] = (self.pore[index] + pore_added).min(1.0);
        self.tick = tick;
        self.revision = self.revision.wrapping_add(1);
        Ok(ShoreWetPulseDelta {
            film_added,
            pore_added,
        })
    }

    pub fn sample_index(&self, index: usize) -> ShoreContactSample {
        let (film, pore) = (self.film[index], self.pore[index]);
        ShoreContactSample {
            film,
            pore,
            total: film.max(pore),
            head_m: self.head_m[index],
            patch: f32::from(self.patch[index]) / 127.0,
            packing: f32::from(self.packing[index]) / 255.0,
        }
    }

    /// Bilinear sample in cell-centre coordinates (`column`, `row`), matching
    /// the host's existing `wetness_at` convention. Samples clamp to the grid.
    pub fn sample_cell(&self, column: f32, row: f32) -> ShoreContactSample {
        let width = self.config.width;
        let height = self.config.height;
        let x = column.clamp(0.0, (width - 1) as f32);
        let z = row.clamp(0.0, (height - 1) as f32);
        let left = x.floor() as usize;
        let upper = z.floor() as usize;
        let right = (left + 1).min(width - 1);
        let lower = (upper + 1).min(height - 1);
        let tx = x - left as f32;
        let tz = z - upper as f32;
        let corner = |cx: usize, cz: usize, weight: f32, acc: &mut ShoreContactSample| {
            let index = cz * width + cx;
            let sample = self.sample_index(index);
            acc.film += sample.film * weight;
            acc.pore += sample.pore * weight;
            acc.head_m += sample.head_m * weight;
            acc.patch += sample.patch * weight;
            acc.packing += sample.packing * weight;
        };
        let mut out = ShoreContactSample::default();
        corner(left, upper, (1.0 - tx) * (1.0 - tz), &mut out);
        corner(right, upper, tx * (1.0 - tz), &mut out);
        corner(left, lower, (1.0 - tx) * tz, &mut out);
        corner(right, lower, tx * tz, &mut out);
        out.total = out.film.max(out.pore);
        out
    }

    /// Bilinear sample at a world-space metre position (same convention as
    /// `ShoreSim::wetness_at`).
    pub fn sample_world(&self, x: f32, z: f32) -> ShoreContactSample {
        let column = (x - self.config.origin_m[0]) / self.config.cell_size_m - 0.5;
        let row = (z - self.config.origin_m[1]) / self.config.cell_size_m - 0.5;
        if !column.is_finite() || !row.is_finite() {
            return ShoreContactSample::default();
        }
        self.sample_cell(column, row)
    }

    /// Advance one fixed tick from Neptune's already-solved water sample.
    ///
    /// Coverage fills `film` quickly and `pore` more slowly (scaled by depth
    /// and speed). Uncovered cells drain both layers; `pore` drying is scaled
    /// by the stable per-cell patch bias and by height above the bounded
    /// groundwater head. No water state is read back or modified.
    pub fn step<F>(&mut self, dt: f32, mut forcing: F) -> Result<(), ShoreContactError>
    where
        F: FnMut(usize) -> WetForcing,
    {
        if !dt.is_finite() || dt <= 0.0 || dt > 1.0 {
            return Err(ShoreContactError::InvalidParameter("dt"));
        }
        let config = self.config;
        let cells = self.cell_count();
        for index in 0..cells {
            let sample = forcing(index);
            require_finite(sample.depth_m, "depth_m")?;
            require_finite(sample.speed_mps, "speed_mps")?;
            let depth = sample.depth_m.max(0.0);
            let speed = sample.speed_mps.max(0.0);
            let wet = !sample.blocked && depth > config.coverage_depth_m;
            if wet {
                // Fast surface film: coverage ramps up quickly toward a full
                // sheen; a thin bore at the edge is still visibly wet.
                let coverage = (depth / 0.09).clamp(0.0, 1.0);
                let film_target = 0.55 + 0.45 * coverage;
                let film_alpha = 1.0 - (-config.film_fill_per_s * dt).exp();
                self.film[index] += (film_target - self.film[index]) * film_alpha;

                // Slow reservoir: depth and speed both increase uptake.
                let depth_factor = (depth / 0.12).clamp(0.15, 1.0);
                let speed_factor = 0.55 + 0.45 * (speed).min(1.0);
                let rate = config.pore_fill_per_s * depth_factor * speed_factor;
                let pore_alpha = 1.0 - (-rate * dt).exp();
                self.pore[index] += (1.0 - self.pore[index]) * pore_alpha;

                // Bounded derived groundwater head: water pumps the table
                // toward the covered surface, but only within max_head_rise_m.
                let target = (self.bed_m[index] + depth * 0.65)
                    .max(config.sea_level_m)
                    .min(config.sea_level_m + config.max_head_rise_m);
                let head_alpha = 1.0 - (-dt / config.head_relax_s).exp();
                self.head_m[index] += (target - self.head_m[index]) * head_alpha;
            } else {
                let above =
                    (self.bed_m[index] - self.head_m[index]).max(0.0) / config.capillary_range_m;
                let height_factor = 1.0 + config.height_dry_scale * above.min(3.0);
                let patch_factor =
                    (1.0 + config.patch_amplitude * f32::from(self.patch[index]) / 127.0).max(0.05);

                let film_keep =
                    (-dt * config.film_drain_per_s * height_factor * (0.8 + 0.2 * patch_factor))
                        .exp();
                self.film[index] *= film_keep;
                if self.film[index] < 1.0e-5 {
                    self.film[index] = 0.0;
                }

                let pore_keep =
                    (-dt * config.pore_drain_per_s * patch_factor * height_factor).exp();
                let mut pore = self.pore[index] * pore_keep;
                let packing = f32::from(self.packing[index]) / 255.0;
                if packing > 0.0 {
                    pore = pore.max(config.packed_pore_floor * packing);
                }
                if pore < 1.0e-5 {
                    pore = 0.0;
                }
                self.pore[index] = pore;

                let head_alpha = 1.0 - (-dt / config.head_relax_s).exp();
                self.head_m[index] += (config.sea_level_m - self.head_m[index]) * head_alpha;
            }
            if self.film[index] > 1.0 {
                self.film[index] = 1.0;
            }
            if self.pore[index] > 1.0 {
                self.pore[index] = 1.0;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    /// Number of cells with `pore > threshold`. A read-only diagnostic helper.
    pub fn pore_cells_above(&self, threshold: f32) -> usize {
        self.pore.iter().filter(|&&value| value > threshold).count()
    }

    /// Number of cells with `film > threshold`.
    pub fn film_cells_above(&self, threshold: f32) -> usize {
        self.film.iter().filter(|&&value| value > threshold).count()
    }

    /// Stable 64-bit fingerprint over every state channel (FNV-1a).
    pub fn state_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |bytes: &[u8]| {
            for &byte in bytes {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        feed(&self.tick.to_le_bytes());
        feed(&self.revision.to_le_bytes());
        for value in self.film.iter().chain(&self.pore).chain(&self.head_m) {
            feed(&value.to_bits().to_le_bytes());
        }
        for value in &self.patch {
            feed(&value.to_le_bytes());
        }
        feed(&self.packing);
        hash
    }

    pub fn state_hash_hex(&self) -> String {
        format!("{:016x}", self.state_hash())
    }

    pub fn snapshot(&self) -> ShoreContactSnapshot {
        ShoreContactSnapshot {
            version: SHORE_CONTACT_SNAPSHOT_VERSION,
            config: self.config,
            tick: self.tick,
            revision: self.revision,
            bed_m: self.bed_m.clone(),
            film: self.film.clone(),
            pore: self.pore.clone(),
            head_m: self.head_m.clone(),
            patch: self.patch.clone(),
            packing: self.packing.clone(),
        }
    }

    /// Rebuild a field from its serde snapshot. Every channel is validated;
    /// a corrupt or mismatched snapshot is rejected instead of partially used.
    pub fn restore(snapshot: ShoreContactSnapshot) -> Result<Self, ShoreContactError> {
        if snapshot.version != SHORE_CONTACT_SNAPSHOT_VERSION {
            return Err(ShoreContactError::InvalidSnapshot("unsupported version"));
        }
        snapshot.config.validate()?;
        let cells = snapshot.config.cell_count();
        let length_of = |name: &'static str, len: usize| {
            if len == cells {
                Ok(())
            } else {
                Err(ShoreContactError::InvalidSnapshot(name))
            }
        };
        length_of("bed_m", snapshot.bed_m.len())?;
        length_of("film", snapshot.film.len())?;
        length_of("pore", snapshot.pore.len())?;
        length_of("head_m", snapshot.head_m.len())?;
        length_of("patch", snapshot.patch.len())?;
        length_of("packing", snapshot.packing.len())?;
        for &value in &snapshot.bed_m {
            require_finite(value, "snapshot.bed_m")?;
        }
        for &value in snapshot.film.iter().chain(&snapshot.pore) {
            require_finite(value, "snapshot.layer")?;
            if !(0.0..=1.0).contains(&value) {
                return Err(ShoreContactError::InvalidSnapshot("layer out of 0..=1"));
            }
        }
        for &value in &snapshot.head_m {
            require_finite(value, "snapshot.head_m")?;
            if value.abs() > 10_000.0 {
                return Err(ShoreContactError::InvalidSnapshot(
                    "groundwater head out of range",
                ));
            }
        }
        Ok(Self {
            config: snapshot.config,
            tick: snapshot.tick,
            revision: snapshot.revision,
            bed_m: snapshot.bed_m,
            film: snapshot.film,
            pore: snapshot.pore,
            head_m: snapshot.head_m,
            patch: snapshot.patch,
            packing: snapshot.packing,
        })
    }
}

/// Configuration for the stranded foam residue companion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreFoamConfig {
    /// Share of the foam that vanishes from a drying cell that becomes residue.
    pub strand_fraction: f32,
    /// Residue below this density is cleared.
    pub min_density: f32,
    /// Slow, thickness-independent dry decay (1/s).
    pub dry_decay_base_per_s: f32,
    /// Extra decay per unit density: thick foam collapses faster than lace.
    pub dry_decay_thickness_per_s: f32,
    /// Re-wetting resuspends residue back into the advected foam field (1/s).
    pub wet_resuspend_per_s: f32,
    pub max_density: f32,
    /// Hard age bound for residue (seconds).
    pub max_age_s: f32,
}

impl Default for ShoreFoamConfig {
    fn default() -> Self {
        Self {
            strand_fraction: 0.62,
            min_density: 0.02,
            dry_decay_base_per_s: 0.012,
            dry_decay_thickness_per_s: 0.055,
            wet_resuspend_per_s: 3.0,
            max_density: 1.0,
            max_age_s: 240.0,
        }
    }
}

impl ShoreFoamConfig {
    pub fn validate(&self) -> Result<(), ShoreContactError> {
        require_range(self.strand_fraction, 0.0, 1.0, "strand_fraction")?;
        require_range(self.min_density, 0.0001, 0.2, "min_density")?;
        require_range(
            self.dry_decay_base_per_s,
            0.00001,
            1.0,
            "dry_decay_base_per_s",
        )?;
        require_range(
            self.dry_decay_thickness_per_s,
            0.0,
            1.0,
            "dry_decay_thickness_per_s",
        )?;
        require_range(self.wet_resuspend_per_s, 0.01, 100.0, "wet_resuspend_per_s")?;
        require_range(self.max_density, 0.1, 2.0, "max_density")?;
        require_range(self.max_age_s, 1.0, 3_600.0, "max_age_s")?;
        Ok(())
    }
}

/// Serde snapshot of the stranded foam residue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreFoamSnapshot {
    pub version: u32,
    pub config: ShoreFoamConfig,
    pub width: u32,
    pub height: u32,
    pub revision: u32,
    pub density: Vec<f32>,
    pub age_s: Vec<f32>,
    /// 1 when the residue is currently stranded on a dry cell.
    pub stranded: Vec<u8>,
}

/// Stranded dry-sand foam residue. Wet foam stays in Neptune's buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreFoamField {
    config: ShoreFoamConfig,
    width: usize,
    height: usize,
    revision: u32,
    density: Vec<f32>,
    age_s: Vec<f32>,
    stranded: Vec<u8>,
}

impl ShoreFoamField {
    pub fn new(
        width: usize,
        height: usize,
        config: ShoreFoamConfig,
    ) -> Result<Self, ShoreContactError> {
        if width == 0
            || height == 0
            || width > SHORE_CONTACT_MAX_DIMENSION
            || height > SHORE_CONTACT_MAX_DIMENSION
            || width.saturating_mul(height) > SHORE_CONTACT_MAX_CELLS
        {
            return Err(ShoreContactError::InvalidDimensions { width, height });
        }
        config.validate()?;
        let cells = width * height;
        Ok(Self {
            config,
            width,
            height,
            revision: 0,
            density: vec![0.0; cells],
            age_s: vec![0.0; cells],
            stranded: vec![0; cells],
        })
    }

    pub fn config(&self) -> &ShoreFoamConfig {
        &self.config
    }

    pub fn len(&self) -> usize {
        self.density.len()
    }

    pub fn is_empty(&self) -> bool {
        self.density.is_empty()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn revision(&self) -> u32 {
        self.revision
    }

    pub fn density(&self) -> &[f32] {
        &self.density
    }

    pub fn age_s(&self) -> &[f32] {
        &self.age_s
    }

    pub fn is_stranded(&self) -> &[u8] {
        &self.stranded
    }

    /// Advance one cell. On a wet cell the residue is resuspended into the
    /// advected surface foam and its lifted amount is returned. On a dry cell
    /// `deposited` is added, the residue ages and decays (thickness-dependent).
    pub fn apply(
        &mut self,
        index: usize,
        dt: f32,
        wet: bool,
        deposited: f32,
    ) -> Result<f32, ShoreContactError> {
        if index >= self.density.len() {
            return Err(ShoreContactError::InvalidParameter("foam index"));
        }
        if !dt.is_finite() || dt <= 0.0 || dt > 1.0 {
            return Err(ShoreContactError::InvalidParameter("dt"));
        }
        if !deposited.is_finite() || deposited < 0.0 {
            return Err(ShoreContactError::NonFinite("deposited"));
        }
        if wet {
            let lift = 1.0 - (-self.config.wet_resuspend_per_s * dt).exp();
            let lifted = self.density[index] * lift;
            self.density[index] -= lifted;
            self.stranded[index] = 0;
            if self.density[index] < self.config.min_density {
                self.density[index] = 0.0;
                self.age_s[index] = 0.0;
            }
            return Ok(lifted);
        }
        let mut density = (self.density[index] + deposited).min(self.config.max_density);
        if density > 0.0 {
            self.age_s[index] += dt;
            let rate =
                self.config.dry_decay_base_per_s + self.config.dry_decay_thickness_per_s * density;
            density *= (-dt * rate).exp();
            if self.age_s[index] > self.config.max_age_s || density < self.config.min_density {
                density = 0.0;
                self.age_s[index] = 0.0;
                self.stranded[index] = 0;
            } else {
                self.stranded[index] = 1;
            }
        } else {
            self.age_s[index] = 0.0;
            self.stranded[index] = 0;
        }
        self.density[index] = density;
        Ok(0.0)
    }

    /// Add a bounded residue contribution from an external water contact.
    ///
    /// The target index must be in this field (whose support must match the
    /// contact field at the call site). `density_inc` is in the same units as
    /// [`ShoreFoamField::density`] and must be finite and non-negative. The
    /// addition clamps to `max_density`; the returned value is the retained
    /// increment. A positive deposit marks the cell stranded, resets its age
    /// and bumps the revision once, leaving the existing drying law untouched.
    pub fn apply_foam_pulse(
        &mut self,
        index: usize,
        density_inc: f32,
    ) -> Result<f32, ShoreContactError> {
        if index >= self.density.len() {
            return Err(ShoreContactError::InvalidParameter("foam pulse index"));
        }
        if !density_inc.is_finite() {
            return Err(ShoreContactError::NonFinite("foam pulse density"));
        }
        if density_inc < 0.0 {
            return Err(ShoreContactError::InvalidParameter("foam pulse density"));
        }
        let added = density_inc.min((self.config.max_density - self.density[index]).max(0.0));
        if added > 0.0 {
            self.density[index] = (self.density[index] + added).min(self.config.max_density);
            self.age_s[index] = 0.0;
            self.stranded[index] = 1;
            self.revision = self.revision.wrapping_add(1);
        }
        Ok(added)
    }

    /// Bump the revision once per host tick.
    pub fn mark_stepped(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn total_density(&self) -> f32 {
        self.density.iter().sum()
    }

    pub fn stranded_cells_above(&self, threshold: f32) -> usize {
        self.density
            .iter()
            .zip(&self.stranded)
            .filter(|(density, stranded)| **stranded != 0 && **density > threshold)
            .count()
    }

    pub fn sample_cell(&self, column: f32, row: f32) -> f32 {
        let x = column.clamp(0.0, (self.width - 1) as f32);
        let z = row.clamp(0.0, (self.height - 1) as f32);
        let left = x.floor() as usize;
        let upper = z.floor() as usize;
        let right = (left + 1).min(self.width - 1);
        let lower = (upper + 1).min(self.height - 1);
        let tx = x - left as f32;
        let tz = z - upper as f32;
        let at = |cx: usize, cz: usize| self.density[cz * self.width + cx];
        (at(left, upper) * (1.0 - tx) + at(right, upper) * tx) * (1.0 - tz)
            + (at(left, lower) * (1.0 - tx) + at(right, lower) * tx) * tz
    }

    pub fn state_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |bytes: &[u8]| {
            for &byte in bytes {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        feed(&self.revision.to_le_bytes());
        for value in self.density.iter().chain(&self.age_s) {
            feed(&value.to_bits().to_le_bytes());
        }
        feed(&self.stranded);
        hash
    }

    pub fn snapshot(&self) -> ShoreFoamSnapshot {
        ShoreFoamSnapshot {
            version: SHORE_FOAM_SNAPSHOT_VERSION,
            config: self.config,
            width: self.width as u32,
            height: self.height as u32,
            revision: self.revision,
            density: self.density.clone(),
            age_s: self.age_s.clone(),
            stranded: self.stranded.clone(),
        }
    }

    pub fn restore(snapshot: ShoreFoamSnapshot) -> Result<Self, ShoreContactError> {
        if snapshot.version != SHORE_FOAM_SNAPSHOT_VERSION {
            return Err(ShoreContactError::InvalidSnapshot(
                "unsupported foam version",
            ));
        }
        let width = snapshot.width as usize;
        let height = snapshot.height as usize;
        if width == 0
            || height == 0
            || width > SHORE_CONTACT_MAX_DIMENSION
            || height > SHORE_CONTACT_MAX_DIMENSION
            || width.saturating_mul(height) > SHORE_CONTACT_MAX_CELLS
        {
            return Err(ShoreContactError::InvalidDimensions { width, height });
        }
        snapshot.config.validate()?;
        let cells = width * height;
        if snapshot.density.len() != cells
            || snapshot.age_s.len() != cells
            || snapshot.stranded.len() != cells
        {
            return Err(ShoreContactError::InvalidSnapshot("foam channel length"));
        }
        for &density in &snapshot.density {
            require_finite(density, "foam.density")?;
            if !(0.0..=snapshot.config.max_density).contains(&density) {
                return Err(ShoreContactError::InvalidSnapshot(
                    "foam density out of range",
                ));
            }
        }
        for &age in &snapshot.age_s {
            require_finite(age, "foam.age_s")?;
            if age < 0.0 || age > snapshot.config.max_age_s {
                return Err(ShoreContactError::InvalidSnapshot("foam age out of range"));
            }
        }
        if snapshot.stranded.iter().any(|&value| value > 1) {
            return Err(ShoreContactError::InvalidSnapshot("foam stranded flag"));
        }
        Ok(Self {
            config: snapshot.config,
            width,
            height,
            revision: snapshot.revision,
            density: snapshot.density,
            age_s: snapshot.age_s,
            stranded: snapshot.stranded,
        })
    }
}

/// Combined serde payload saved by the Surf Cove checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShoreMemorySnapshot {
    pub contact: ShoreContactSnapshot,
    pub foam: ShoreFoamSnapshot,
}

/// Measured result of the deterministic S0 persistence fixture.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct S0FixtureReport {
    pub fixture_width: usize,
    pub fixture_height: usize,
    pub ever_wetted_cells: usize,
    pub footprint_cells: usize,
    pub film_max_at_8s: f32,
    pub pore_median_at_8s: f32,
    pub pore_fraction_above_0_15_at_8s: f32,
    pub pore_fraction_above_0_15_at_30s: f32,
    pub pore_fraction_above_0_15_at_60s: f32,
    pub pore_fraction_above_0_15_at_180s: f32,
    pub dry_control_max_pore: f32,
    pub dry_control_max_film: f32,
    pub film_drains_before_pore: bool,
    pub seed_gate_passed: bool,
}

impl S0FixtureReport {
    /// True when every S0 seed threshold holds. The report is printed even
    /// when a gate fails so the measured values are never hidden.
    pub fn evaluate_gates(&self) -> bool {
        self.film_max_at_8s < S0_FILM_BELOW_AT_8S
            && self.pore_median_at_8s > S0_PORE_ABOVE_AT_8S
            && self.pore_fraction_above_0_15_at_30s >= S0_FOOTPRINT_PORE_30S
            && self.pore_fraction_above_0_15_at_180s < S0_FOOTPRINT_PORE_180S
            && self.dry_control_max_pore < S0_DRY_CONTROL_PORE_MAX
            && self.dry_control_max_film < S0_DRY_CONTROL_FILM_MAX
            && self.film_drains_before_pore
    }
}

fn fixture_level(t: f32) -> f32 {
    // Five-second run-up and backwash: rise over 2 s, hold 1 s, recede 2 s.
    if t < 2.0 {
        t / 2.0 * 0.55
    } else if t < 3.0 {
        0.55
    } else {
        (1.0 - (t - 3.0) / 2.0).max(0.0) * 0.55
    }
}

/// Run the deterministic S0 fixture: a sloping 0.40 m beach, one 5 s bore to
/// +0.55 m, then 180 s of dry-out. The fixture uses the actual field code and
/// the S0 seed config (width 24 to keep the unit test fast; thresholds are
/// fractions of the wetted footprint). Returns the measured report.
pub fn s0_fixture() -> Result<S0FixtureReport, ShoreContactError> {
    const DT: f32 = 1.0 / 60.0;
    const FIXTURE_WIDTH: usize = 24;
    const FIXTURE_HEIGHT: usize = 80;
    let mut config = ShoreContactConfig::default();
    config.width = FIXTURE_WIDTH;
    config.height = FIXTURE_HEIGHT;
    // Keep the field's default seed; the smaller x extent just narrows the
    // transect and the patch distribution still spans the full seed space.
    let bed: Vec<f32> = (0..config.cell_count())
        .map(|index| {
            let row = index / config.width;
            let z = config.origin_m[1] + (row as f32 + 0.5) * config.cell_size_m;
            0.15 * z
        })
        .collect();
    let mut field = ShoreContactField::new(config, &bed)?;
    let mut ever_wetted = vec![false; config.cell_count()];
    let mut dry_control = vec![true; config.cell_count()];

    for tick in 0..300 {
        let level = fixture_level(tick as f32 * DT);
        field.step(DT, |index| {
            let depth = (level - bed[index]).max(0.0);
            WetForcing {
                depth_m: depth,
                speed_mps: if depth > config.coverage_depth_m {
                    0.6
                } else {
                    0.0
                },
                blocked: false,
            }
        })?;
        for index in 0..config.cell_count() {
            if (level - bed[index]) > config.coverage_depth_m {
                ever_wetted[index] = true;
                dry_control[index] = false;
            }
        }
    }

    let footprint: Vec<usize> = field
        .pore
        .iter()
        .enumerate()
        .filter(|(_, pore)| **pore >= 0.15)
        .map(|(index, _)| index)
        .collect();
    let ever_wetted_cells = ever_wetted.iter().filter(|&&seen| seen).count();
    let mut dry_control_max_pore = 0.0_f32;
    let mut dry_control_max_film = 0.0_f32;
    for index in 0..config.cell_count() {
        if dry_control[index] {
            dry_control_max_pore = dry_control_max_pore.max(field.pore[index]);
            dry_control_max_film = dry_control_max_film.max(field.film[index]);
        }
    }

    let mut film_max_at_8s = 0.0_f32;
    let mut pore_median_at_8s = 0.0_f32;
    let mut fraction_8 = 0.0_f32;
    let mut fraction_30 = 0.0_f32;
    let mut fraction_60 = 0.0_f32;
    let mut fraction_180 = 0.0_f32;
    let mut elapsed = 0usize;
    for &(seconds, slot) in &[
        (8usize, 0usize),
        (30usize, 1usize),
        (60usize, 2usize),
        (180usize, 3usize),
    ] {
        while elapsed < seconds * 60 {
            field.step(DT, |_| WetForcing::default())?;
            elapsed += 1;
            for index in 0..config.cell_count() {
                if dry_control[index] {
                    dry_control_max_pore = dry_control_max_pore.max(field.pore[index]);
                    dry_control_max_film = dry_control_max_film.max(field.film[index]);
                }
            }
        }
        let fraction = if footprint.is_empty() {
            0.0
        } else {
            footprint
                .iter()
                .filter(|&&index| field.pore[index] > 0.15)
                .count() as f32
                / footprint.len() as f32
        };
        match slot {
            0 => {
                film_max_at_8s = footprint
                    .iter()
                    .map(|&index| field.film[index])
                    .fold(0.0_f32, f32::max);
                let mut values: Vec<f32> =
                    footprint.iter().map(|&index| field.pore[index]).collect();
                values.sort_by(f32::total_cmp);
                pore_median_at_8s = values.get(values.len() / 2).copied().unwrap_or(0.0);
                fraction_8 = fraction;
            }
            1 => fraction_30 = fraction,
            2 => fraction_60 = fraction,
            _ => fraction_180 = fraction,
        }
    }
    let mut report = S0FixtureReport {
        fixture_width: FIXTURE_WIDTH,
        fixture_height: FIXTURE_HEIGHT,
        ever_wetted_cells,
        footprint_cells: footprint.len(),
        film_max_at_8s,
        pore_median_at_8s,
        pore_fraction_above_0_15_at_8s: fraction_8,
        pore_fraction_above_0_15_at_30s: fraction_30,
        pore_fraction_above_0_15_at_60s: fraction_60,
        pore_fraction_above_0_15_at_180s: fraction_180,
        dry_control_max_pore,
        dry_control_max_film,
        film_drains_before_pore: film_max_at_8s < S0_FILM_BELOW_AT_8S
            && pore_median_at_8s > S0_PORE_ABOVE_AT_8S,
        seed_gate_passed: false,
    };
    report.seed_gate_passed = report.evaluate_gates();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn small_field(width: usize, height: usize, bed: f32) -> ShoreContactField {
        let mut config = ShoreContactConfig::default();
        config.width = width;
        config.height = height;
        ShoreContactField::new(config, &vec![bed; width * height]).unwrap()
    }

    #[test]
    fn config_validation_rejects_non_finite_and_out_of_range() {
        let config = ShoreContactConfig::default();
        assert!(config.validate().is_ok());

        let mut bad = config;
        bad.film_drain_per_s = f32::NAN;
        assert!(matches!(
            ShoreContactField::new(bad, &vec![0.0; config.cell_count()]),
            Err(ShoreContactError::NonFinite(_))
        ));
        let mut bad = config;
        bad.pore_drain_per_s = -1.0;
        assert_eq!(
            bad.validate(),
            Err(ShoreContactError::InvalidParameter("pore_drain_per_s"))
        );
        let mut bad = config;
        bad.patch_amplitude = 1.5;
        assert_eq!(
            bad.validate(),
            Err(ShoreContactError::InvalidParameter("patch_amplitude"))
        );
        let mut bad = config;
        bad.width = 0;
        assert!(matches!(
            bad.validate(),
            Err(ShoreContactError::InvalidDimensions { .. })
        ));
        let mut bad = config;
        bad.width = 2000;
        assert!(matches!(
            bad.validate(),
            Err(ShoreContactError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            ShoreContactField::new(config, &[0.0; 10]),
            Err(ShoreContactError::LengthMismatch { .. })
        ));
        let mut bed = vec![0.0; config.cell_count()];
        bed[3] = f32::INFINITY;
        assert!(matches!(
            ShoreContactField::new(config, &bed),
            Err(ShoreContactError::NonFinite(_))
        ));
        assert!(!config.validate().is_err());
        // dt and forcing are validated at step time too.
        let mut field = small_field(2, 2, 0.0);
        assert!(field.step(0.0, |_| WetForcing::default()).is_err());
        assert!(
            field
                .step(DT, |_| WetForcing {
                    depth_m: f32::NAN,
                    ..WetForcing::default()
                })
                .is_err()
        );
    }

    #[test]
    fn two_layers_fill_and_film_recedes_before_pore() {
        let mut field = small_field(2, 2, 0.0);
        let config = *field.config();
        // Two seconds of 12 cm water at 1 m/s fills both layers.
        for _ in 0..120 {
            field
                .step(DT, |_| WetForcing {
                    depth_m: 0.12,
                    speed_mps: 1.0,
                    blocked: false,
                })
                .unwrap();
        }
        let wet = field.sample_index(0);
        assert!(wet.film > 0.9, "film {wet:?}");
        assert!(wet.pore > 0.7, "pore {wet:?}");

        let mut dry_8s = field.clone();
        for _ in 0..(8 * 60) {
            dry_8s.step(DT, |_| WetForcing::default()).unwrap();
        }
        let at_8 = dry_8s.sample_index(0);
        assert!(at_8.film < S0_FILM_BELOW_AT_8S, "film after 8 s: {at_8:?}");
        assert!(at_8.pore > S0_PORE_ABOVE_AT_8S, "pore after 8 s: {at_8:?}");
        assert!(at_8.film < at_8.pore);
        for _ in 0..(22 * 60) {
            dry_8s.step(DT, |_| WetForcing::default()).unwrap();
        }
        let at_30 = dry_8s.sample_index(0);
        assert!(at_30.film < at_30.pore, "at 30 s: {at_30:?}");
        assert!(at_30.film < 0.005);

        // An untouched control cell in the same field stays dry.
        let mut control = small_field(2, 2, 0.0);
        for _ in 0..(180 * 60) {
            control.step(DT, |_| WetForcing::default()).unwrap();
        }
        assert_eq!(control.sample_index(0).film, 0.0);
        assert_eq!(control.sample_index(0).pore, 0.0);
        assert!(config.pore_drain_per_s > 0.0);
    }

    #[test]
    fn blocking_blocked_cells_does_not_wet_them() {
        let mut field = small_field(2, 2, 0.0);
        for _ in 0..120 {
            field
                .step(DT, |_| WetForcing {
                    depth_m: 0.3,
                    speed_mps: 1.0,
                    blocked: true,
                })
                .unwrap();
        }
        assert_eq!(field.pore_cells_above(0.0), 0);
        assert_eq!(field.film_cells_above(0.0), 0);
    }

    #[test]
    fn patch_bias_is_stable_and_seeded() {
        let a = ShoreContactConfig::default();
        let mut b = a;
        b.seed = a.seed.wrapping_add(1);
        let bed = vec![0.0; a.cell_count()];
        let first = ShoreContactField::new(a, &bed).unwrap();
        let again = ShoreContactField::new(a, &bed).unwrap();
        let other = ShoreContactField::new(b, &bed).unwrap();
        assert_eq!(first.patch(), again.patch());
        assert_ne!(first.patch(), other.patch());
        assert!(first.patch().iter().any(|&value| value != 0));
        assert!(first.patch().iter().all(|&value| value >= -127));

        // Same forcing, same seed => bit-identical state after many ticks.
        let mut one = first.clone();
        let mut two = again.clone();
        for _ in 0..240 {
            let force = |index: usize| WetForcing {
                depth_m: if index % 5 == 0 { 0.11 } else { 0.0 },
                speed_mps: 0.7,
                blocked: false,
            };
            one.step(DT, force).unwrap();
            two.step(DT, force).unwrap();
        }
        assert_eq!(one.state_hash(), two.state_hash());
        assert_eq!(one.snapshot(), two.snapshot());
        assert_ne!(one.state_hash(), other.state_hash());
    }

    #[test]
    fn snapshot_round_trip_is_exact_and_resumes_identically() {
        let mut field = small_field(8, 6, 0.1);
        let force = |index: usize| WetForcing {
            depth_m: if index % 7 < 3 { 0.14 } else { 0.0 },
            speed_mps: 0.8,
            blocked: false,
        };
        for _ in 0..180 {
            field.step(DT, force).unwrap();
        }
        let snapshot = field.snapshot();
        let bytes = serde_json::to_vec(&snapshot).unwrap();
        let decoded: ShoreContactSnapshot = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(snapshot, decoded);
        let mut restored = ShoreContactField::restore(decoded).unwrap();
        assert_eq!(restored.state_hash(), field.state_hash());
        assert_eq!(restored.tick(), field.tick());
        assert_eq!(restored.revision(), field.revision());
        for _ in 0..600 {
            field.step(DT, force).unwrap();
            restored.step(DT, force).unwrap();
        }
        assert_eq!(restored.snapshot(), field.snapshot());
        assert_eq!(restored.state_hash(), field.state_hash());

        // Version and bounds are validated on restore.
        let mut bad = field.snapshot();
        bad.version += 1;
        assert!(ShoreContactField::restore(bad).is_err());
        let mut bad = field.snapshot();
        bad.pore[0] = 2.0;
        assert!(ShoreContactField::restore(bad).is_err());
        let mut bad = field.snapshot();
        bad.pore.pop();
        assert!(ShoreContactField::restore(bad).is_err());
    }

    #[test]
    fn packing_floor_only_affects_packing_cells() {
        let mut field = small_field(2, 1, 0.4);
        for _ in 0..120 {
            field
                .step(DT, |_| WetForcing {
                    depth_m: 0.12,
                    speed_mps: 1.0,
                    blocked: false,
                })
                .unwrap();
        }
        field.set_packing(0, 255).unwrap();
        for _ in 0..(180 * 60) {
            field.step(DT, |_| WetForcing::default()).unwrap();
        }
        let packed = field.sample_index(0).pore;
        let loose = field.sample_index(1).pore;
        assert!(packed >= field.config().packed_pore_floor - 1e-5);
        assert!(loose < packed, "{loose} vs {packed}");
    }

    #[test]
    fn groundwater_head_is_bounded_and_relaxes() {
        let mut field = small_field(2, 2, 0.2);
        for _ in 0..300 {
            field
                .step(DT, |_| WetForcing {
                    depth_m: 0.25,
                    speed_mps: 1.0,
                    blocked: false,
                })
                .unwrap();
        }
        let head = field.head_m()[0];
        assert!(head > 0.0);
        assert!(head <= field.config().sea_level_m + field.config().max_head_rise_m + 1e-6);
        for _ in 0..(120 * 60) {
            field.step(DT, |_| WetForcing::default()).unwrap();
        }
        let relaxed = field.head_m()[0];
        assert!(relaxed < head);
        assert!(relaxed.abs() < 0.01);
    }

    #[test]
    fn s0_fixture_meets_seed_gates_and_records_measured_values() {
        let report = s0_fixture().unwrap();
        println!("S0_FIXTURE_REPORT {report:?}");
        println!(
            "S0 seed gates: film@8s {:.4} < {:.2}; pore median@8s {:.3} > {:.2}; \
             footprint>0.15: 8s {:.1}% 30s {:.1}% 60s {:.1}% 180s {:.1}%; \
             dry control pore {:.4} film {:.4}",
            report.film_max_at_8s,
            S0_FILM_BELOW_AT_8S,
            report.pore_median_at_8s,
            S0_PORE_ABOVE_AT_8S,
            report.pore_fraction_above_0_15_at_8s * 100.0,
            report.pore_fraction_above_0_15_at_30s * 100.0,
            report.pore_fraction_above_0_15_at_60s * 100.0,
            report.pore_fraction_above_0_15_at_180s * 100.0,
            report.dry_control_max_pore,
            report.dry_control_max_film,
        );
        assert!(report.footprint_cells > 0);
        assert!(report.ever_wetted_cells >= report.footprint_cells);
        assert!(report.film_max_at_8s < S0_FILM_BELOW_AT_8S, "{report:?}");
        assert!(report.pore_median_at_8s > S0_PORE_ABOVE_AT_8S, "{report:?}");
        assert!(
            report.pore_fraction_above_0_15_at_30s >= S0_FOOTPRINT_PORE_30S,
            "{report:?}"
        );
        assert!(
            report.pore_fraction_above_0_15_at_180s < S0_FOOTPRINT_PORE_180S,
            "{report:?}"
        );
        assert!(report.dry_control_max_pore < S0_DRY_CONTROL_PORE_MAX);
        assert!(report.dry_control_max_film < S0_DRY_CONTROL_FILM_MAX);
        assert!(report.seed_gate_passed);
    }

    #[test]
    fn stranded_foam_survives_two_backwash_cycles_and_decays() {
        let config = ShoreFoamConfig::default();
        let mut field = ShoreFoamField::new(3, 1, config).unwrap();
        // A thick bore deposits a stranded layer when the water leaves.
        let deposited = 0.8 * config.strand_fraction;
        field.apply(0, DT, false, deposited).unwrap();
        field.apply(1, DT, false, 0.2).unwrap();
        field.mark_stepped();
        assert!(field.density()[0] > 0.1);
        assert_eq!(field.is_stranded()[0], 1);

        // Two full backwash cycles later the residue is still on the sand.
        let mut second_cycle = None;
        for tick in 0..(2.0 * S0_FOAM_CYCLE_S * 60.0) as usize {
            field.apply(0, DT, false, 0.0).unwrap();
            field.apply(1, DT, false, 0.0).unwrap();
            if tick + 1 == (S0_FOAM_CYCLE_S * 60.0) as usize {
                second_cycle = Some(field.density()[0]);
            }
        }
        assert!(field.density()[0] > S0_FOAM_TWO_CYCLES_MIN);
        assert!(second_cycle.unwrap() > field.density()[0]);
        // Thick foam loses a larger share of its density than lace.
        let thick_after = field.density()[0];
        let lace_after = field.density()[1];
        assert!(thick_after / deposited < lace_after / 0.2);

        // ... but not forever: below 0.02 by the agreed age.
        let remaining = S0_FOAM_LATE_AGE_S - 2.0 * S0_FOAM_CYCLE_S;
        for _ in 0..(remaining * 60.0) as usize {
            field.apply(0, DT, false, 0.0).unwrap();
        }
        assert!(field.density()[0] < S0_FOAM_LATE_MAX);

        // Re-wetting lifts the residue into the advected surface foam.
        let mut wet = ShoreFoamField::new(1, 1, config).unwrap();
        wet.apply(0, 1.0, false, 0.4).unwrap();
        let lifted = wet.apply(0, DT, true, 0.0).unwrap();
        assert!(lifted > 0.0);
        assert!(wet.density()[0] < 0.4);
    }

    #[test]
    fn foam_snapshot_round_trip_is_exact() {
        let mut field = ShoreFoamField::new(4, 3, ShoreFoamConfig::default()).unwrap();
        for tick in 0..120 {
            field
                .apply(0, DT, false, if tick < 30 { 0.02 } else { 0.0 })
                .unwrap();
            field.apply(1, DT, tick % 10 < 2, 0.0).unwrap();
        }
        field.mark_stepped();
        let snapshot = field.snapshot();
        let bytes = serde_json::to_vec(&snapshot).unwrap();
        let decoded: ShoreFoamSnapshot = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(snapshot, decoded);
        let mut restored = ShoreFoamField::restore(decoded).unwrap();
        assert_eq!(restored.state_hash(), field.state_hash());
        for _ in 0..300 {
            field.apply(0, DT, false, 0.0).unwrap();
            restored.apply(0, DT, false, 0.0).unwrap();
        }
        assert_eq!(restored.snapshot(), field.snapshot());
        assert_eq!(restored.density(), field.density());
        let mut bad = field.snapshot();
        bad.stranded[0] = 2;
        assert!(ShoreFoamField::restore(bad).is_err());
    }

    #[test]
    fn wet_pulse_clamps_and_rejects_without_mutation() {
        let mut field = small_field(2, 2, 0.0);
        let initial = field.state_hash();
        assert!(field.apply_wet_pulse(0, f32::NAN, 0.1, 0).is_err());
        assert!(field.apply_wet_pulse(0, 0.1, f32::INFINITY, 0).is_err());
        assert!(field.apply_wet_pulse(0, -0.1, 0.1, 0).is_err());
        assert!(field.apply_wet_pulse(0, 0.1, -0.1, 0).is_err());
        assert!(field.apply_wet_pulse(4, 0.1, 0.1, 0).is_err());
        assert_eq!(field.state_hash(), initial);

        let delta = field.apply_wet_pulse(1, 0.6, 0.4, 5).unwrap();
        assert_eq!(
            delta,
            ShoreWetPulseDelta {
                film_added: 0.6,
                pore_added: 0.4,
            }
        );
        assert_eq!(field.tick(), 5);
        assert_eq!(field.film()[1], 0.6);
        assert_eq!(field.pore()[1], 0.4);
        assert_eq!(field.film()[0], 0.0);
        assert_eq!(field.pore()[0], 0.0);

        let before_stale = field.state_hash();
        assert!(field.apply_wet_pulse(1, 0.1, 0.1, 4).is_err());
        assert_eq!(field.state_hash(), before_stale);

        let clamped = field.apply_wet_pulse(1, 5.0, 5.0, 5).unwrap();
        assert!((clamped.film_added - 0.4).abs() < 1.0e-6);
        assert!((clamped.pore_added - 0.6).abs() < 1.0e-6);
        assert_eq!(field.film()[1], 1.0);
        assert_eq!(field.pore()[1], 1.0);

        let revision = field.revision();
        let saturated = field.apply_wet_pulse(1, 1.0, 1.0, 5).unwrap();
        assert_eq!(saturated, ShoreWetPulseDelta::default());
        assert_eq!(field.film()[1], 1.0);
        assert_eq!(field.pore()[1], 1.0);
        assert_eq!(field.revision(), revision.wrapping_add(1));
    }

    #[test]
    fn foam_pulse_clamps_and_rejects_without_mutation() {
        let mut field = ShoreFoamField::new(2, 2, ShoreFoamConfig::default()).unwrap();
        let initial = field.state_hash();
        assert!(field.apply_foam_pulse(0, f32::NAN).is_err());
        assert!(field.apply_foam_pulse(0, -0.1).is_err());
        assert!(field.apply_foam_pulse(4, 0.1).is_err());
        assert_eq!(field.state_hash(), initial);

        let added = field.apply_foam_pulse(0, 0.3).unwrap();
        assert_eq!(added, 0.3);
        assert_eq!(field.density()[0], 0.3);
        assert_eq!(field.is_stranded()[0], 1);
        assert_eq!(field.age_s()[0], 0.0);

        let clamped = field.apply_foam_pulse(0, 10.0).unwrap();
        assert!((clamped - 0.7).abs() < 1.0e-6);
        assert_eq!(field.density()[0], field.config().max_density);

        let revision = field.revision();
        assert_eq!(field.apply_foam_pulse(0, 1.0).unwrap(), 0.0);
        assert_eq!(field.revision(), revision);
        assert_eq!(field.density()[1], 0.0);
    }
}
