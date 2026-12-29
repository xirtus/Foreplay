// SPDX-License-Identifier: MPL-2.0
//! Dynamic Weather & Deformable Surface Fields.
//!
//! Couples atmospheric precipitation (`Clear`, `Rain`, `Storm`, `Snow`, `Blizzard`) and
//! interactive surface deformation (footprints, tire ruts, thermal blast scorch) into a
//! zero-allocation 2D world-space field that produces synchronized:
//!
//! - [`DynamicWearLatents`] directly consumable by [`crate::InlineFntcMaterialEvaluator`],
//! - physical locomotion parameters (`tire_grip_multiplier`, `footstep_drag`,
//!   `deformation_depth_m`, `snow_depth_m`, `puddle_depth_m`), and
//! - acoustic/foley coupling (`acoustic_absorption`, `surface_sound_tag`).

pub mod contact;
pub mod history;

use bevy_math::Vec3;

use crate::neural_microframe::DynamicWearLatents;

/// Maximum snow accumulation height stored per cell (meters).
pub const MAX_SNOW_DEPTH_M: f32 = 2.0;

/// Maximum carved tire/footprint rut depth stored per cell (meters).
pub const MAX_RUT_DEPTH_M: f32 = 0.5;

/// Maximum standing puddle water depth reported by [`SurfaceCouplingSample`] (meters).
pub const MAX_PUDDLE_DEPTH_M: f32 = 0.15;

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Active atmospheric weather state driving surface wetness, snow accumulation, and erosion.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum WeatherCondition {
    /// Dry, clear sky: evaporates surface wetness and slowly relaxes soft ruts.
    #[default]
    Clear,
    /// Steady rainfall accumulating surface wetness and puddles (`intensity` in `0.0..=1.0`).
    Rain { intensity: f32 },
    /// Wind-driven rainstorm with accelerated wetness accumulation and snow melt.
    Storm { intensity: f32, wind: Vec3 },
    /// Calm snowfall accumulating snow depth and filling shallow ruts (`intensity` in `0.0..=1.0`).
    Snow { intensity: f32 },
    /// Heavy wind-driven snowfall with rapid accumulation and drift fill.
    Blizzard { intensity: f32, wind: Vec3 },
}

/// Underlying terrain / structural material beneath the dynamic weather & deformation layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceMaterialType {
    /// Paved road or concrete surface.
    #[default]
    Asphalt,
    /// Unpaved soil that turns slick and sticky when wet.
    DirtMud,
    /// Vegetated ground with moderate acoustic damping.
    Grass,
    /// Permanent or compacted snowpack terrain.
    SnowPack,
    /// Industrial steel / sheet metal (low acoustic absorption, high wet-slip and rust patina).
    Metal,
}

/// Synchronized visual, physical, and acoustic surface coupling sample at a world XZ coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceCouplingSample {
    /// Dynamic wear latents ready to pass straight into [`crate::InlineFntcMaterialEvaluator`].
    pub wear_latents: DynamicWearLatents,
    /// Carved footprint/tire rut depth at the sample point (meters).
    pub deformation_depth_m: f32,
    /// Accumulated snow depth at the sample point (meters).
    pub snow_depth_m: f32,
    /// Standing puddle depth at the sample point (meters).
    pub puddle_depth_m: f32,
    /// Effective tire traction multiplier (`0.15..=1.0`).
    pub tire_grip_multiplier: f32,
    /// Footstep traversal drag coefficient (`0.0..=1.0`).
    pub footstep_drag: f32,
    /// Surface acoustic absorption coefficient (`0.0..=1.0`; snow strongly absorbs sound).
    pub acoustic_absorption: f32,
    /// Foley / audio trigger tag (`"puddle_splash"`, `"snow_crunch"`, `"wet_mud"`, `"dry_asphalt"`, etc.).
    pub surface_sound_tag: &'static str,
}

/// Pre-allocated 2D world-space field tracking dynamic weather accumulation and surface deformation.
///
/// All runtime update methods (`step_weather`, `stamp_footprint_or_tire`, `stamp_blast_scorch`,
/// and `sample_coupling`) execute with **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct DeformableSurfaceField {
    width: usize,
    height: usize,
    cell_size_m: f32,
    world_origin_xz: [f32; 2],
    wetness: Vec<f32>,
    snow_depth: Vec<f32>,
    deformation_rut: Vec<f32>,
    scorch: Vec<f32>,
}

impl DeformableSurfaceField {
    /// Allocate a new zeroed deformable surface field covering `width × height` cells.
    ///
    /// Dimensions are clamped to at least `1 × 1`, and `cell_size_m` defaults to `0.25` m
    /// if non-finite or non-positive.
    #[must_use]
    pub fn new(width: usize, height: usize, cell_size_m: f32, world_origin_xz: [f32; 2]) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let cell_size_m = if cell_size_m.is_finite() && cell_size_m > 1e-4 {
            cell_size_m
        } else {
            0.25
        };
        let world_origin_xz = [
            sanitize_finite(world_origin_xz[0], 0.0),
            sanitize_finite(world_origin_xz[1], 0.0),
        ];
        let cell_count = width.saturating_mul(height);

        Self {
            width,
            height,
            cell_size_m,
            world_origin_xz,
            wetness: vec![0.0; cell_count],
            snow_depth: vec![0.0; cell_count],
            deformation_rut: vec![0.0; cell_count],
            scorch: vec![0.0; cell_count],
        }
    }

    /// Grid width in cells along world +X.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Grid height in cells along world +Z.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Edge length of a single square cell in meters.
    #[inline]
    #[must_use]
    pub const fn cell_size_m(&self) -> f32 {
        self.cell_size_m
    }

    /// World-space `[x, z]` origin of cell `(0, 0)`'s minimum corner.
    #[inline]
    #[must_use]
    pub const fn world_origin_xz(&self) -> [f32; 2] {
        self.world_origin_xz
    }

    /// Total number of pre-allocated cells (`width * height`).
    #[inline]
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.wetness.len()
    }

    /// Read-only view of the wetness channel (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn wetness_grid(&self) -> &[f32] {
        &self.wetness
    }

    /// Read-only view of the snow depth channel (meters).
    #[inline]
    #[must_use]
    pub fn snow_depth_grid(&self) -> &[f32] {
        &self.snow_depth
    }

    /// Read-only view of the carved footprint/tire rut depth channel (meters).
    #[inline]
    #[must_use]
    pub fn deformation_rut_grid(&self) -> &[f32] {
        &self.deformation_rut
    }

    /// Read-only view of the blast scorch channel (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn scorch_grid(&self) -> &[f32] {
        &self.scorch
    }

    /// Return the allocated capacities `(wetness, snow_depth, deformation_rut, scorch)`
    /// for zero-reallocation verification.
    #[inline]
    #[must_use]
    pub fn buffer_capacities(&self) -> (usize, usize, usize, usize) {
        (
            self.wetness.capacity(),
            self.snow_depth.capacity(),
            self.deformation_rut.capacity(),
            self.scorch.capacity(),
        )
    }

    /// Advance weather accumulation, evaporation, snow melt, and rut relaxation in-place.
    ///
    /// Performs zero heap allocations.
    pub fn step_weather(&mut self, dt_secs: f32, weather: WeatherCondition) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }

        let len = self.wetness.len();
        match weather {
            WeatherCondition::Clear => {
                let evap = 0.06 * dt_secs;
                let snow_sublimate = 0.001 * dt_secs;
                let rut_relax = 0.004 * dt_secs;
                let scorch_fade = 0.0005 * dt_secs;
                for i in 0..len {
                    self.wetness[i] = (self.wetness[i] - evap).max(0.0);
                    self.snow_depth[i] = (self.snow_depth[i] - snow_sublimate).max(0.0);
                    self.deformation_rut[i] = (self.deformation_rut[i] - rut_relax).max(0.0);
                    self.scorch[i] = (self.scorch[i] - scorch_fade).max(0.0);
                }
            }
            WeatherCondition::Rain { intensity } => {
                let i_clamped = clamp01(intensity);
                let wet_add = i_clamped * 0.25 * dt_secs;
                let snow_melt = i_clamped * 0.045 * dt_secs;
                let rut_relax = (0.006 + 0.014 * i_clamped) * dt_secs;
                let scorch_wash = i_clamped * 0.015 * dt_secs;
                for i in 0..len {
                    let prev_snow = self.snow_depth[i];
                    let new_snow = (prev_snow - snow_melt).max(0.0);
                    let melted = prev_snow - new_snow;
                    self.snow_depth[i] = new_snow;
                    self.wetness[i] = (self.wetness[i] + wet_add + melted * 1.5).min(1.0);
                    self.deformation_rut[i] = (self.deformation_rut[i] - rut_relax).max(0.0);
                    self.scorch[i] = (self.scorch[i] - scorch_wash).max(0.0);
                }
            }
            WeatherCondition::Storm { intensity, wind } => {
                let i_clamped = clamp01(intensity);
                let wind_speed = sanitize_finite(wind.length(), 0.0).clamp(0.0, 50.0) / 50.0;
                let wet_add = i_clamped * (0.35 + 0.15 * wind_speed) * dt_secs;
                let snow_melt = i_clamped * (0.06 + 0.03 * wind_speed) * dt_secs;
                let rut_relax = (0.010 + 0.020 * i_clamped) * dt_secs;
                let scorch_wash = i_clamped * (0.02 + 0.01 * wind_speed) * dt_secs;
                for i in 0..len {
                    let prev_snow = self.snow_depth[i];
                    let new_snow = (prev_snow - snow_melt).max(0.0);
                    let melted = prev_snow - new_snow;
                    self.snow_depth[i] = new_snow;
                    self.wetness[i] = (self.wetness[i] + wet_add + melted * 1.5).min(1.0);
                    self.deformation_rut[i] = (self.deformation_rut[i] - rut_relax).max(0.0);
                    self.scorch[i] = (self.scorch[i] - scorch_wash).max(0.0);
                }
            }
            WeatherCondition::Snow { intensity } => {
                let i_clamped = clamp01(intensity);
                let snow_add = i_clamped * 0.03 * dt_secs;
                let freeze_dry = (0.02 + 0.02 * i_clamped) * dt_secs;
                let rut_fill = i_clamped * 0.012 * dt_secs;
                for i in 0..len {
                    self.snow_depth[i] = (self.snow_depth[i] + snow_add).min(MAX_SNOW_DEPTH_M);
                    self.wetness[i] = (self.wetness[i] - freeze_dry).max(0.0);
                    self.deformation_rut[i] = (self.deformation_rut[i] - rut_fill).max(0.0);
                }
            }
            WeatherCondition::Blizzard { intensity, wind } => {
                let i_clamped = clamp01(intensity);
                let wind_speed = sanitize_finite(wind.length(), 0.0).clamp(0.0, 50.0) / 50.0;
                let snow_add = i_clamped * (0.055 + 0.025 * wind_speed) * dt_secs;
                let freeze_dry = (0.03 + 0.03 * i_clamped) * dt_secs;
                let rut_fill = i_clamped * (0.025 + 0.015 * wind_speed) * dt_secs;
                for i in 0..len {
                    self.snow_depth[i] = (self.snow_depth[i] + snow_add).min(MAX_SNOW_DEPTH_M);
                    self.wetness[i] = (self.wetness[i] - freeze_dry).max(0.0);
                    self.deformation_rut[i] = (self.deformation_rut[i] - rut_fill).max(0.0);
                }
            }
        }
    }

    /// Carve a circular footprint or tire rut into `deformation_rut` and compress `snow_depth`.
    ///
    /// Returns the number of modified grid cells. Performs zero heap allocations.
    pub fn stamp_footprint_or_tire(
        &mut self,
        world_xz: [f32; 2],
        radius_m: f32,
        depth_m: f32,
    ) -> usize {
        if !world_xz[0].is_finite()
            || !world_xz[1].is_finite()
            || !radius_m.is_finite()
            || !depth_m.is_finite()
            || radius_m <= 0.0
            || depth_m <= 0.0
        {
            return 0;
        }

        let Some((min_x, max_x, min_z, max_z)) = self.circle_cell_bounds(world_xz, radius_m) else {
            return 0;
        };

        let radius_sq = radius_m * radius_m;
        let inv_radius = 1.0 / radius_m;
        let mut modified = 0usize;

        for z in min_z..=max_z {
            let cell_z = self.world_origin_xz[1] + (z as f32 + 0.5) * self.cell_size_m;
            let dz = cell_z - world_xz[1];
            let dz_sq = dz * dz;
            let row_offset = z * self.width;

            for x in min_x..=max_x {
                let cell_x = self.world_origin_xz[0] + (x as f32 + 0.5) * self.cell_size_m;
                let dx = cell_x - world_xz[0];
                let dist_sq = dx * dx + dz_sq;
                if dist_sq >= radius_sq {
                    continue;
                }

                let r_norm = (dist_sq.sqrt() * inv_radius).clamp(0.0, 1.0);
                let weight = 1.0 - r_norm * r_norm;
                if weight <= 0.0 {
                    continue;
                }

                let idx = row_offset + x;
                let delta = depth_m * weight;
                self.deformation_rut[idx] =
                    (self.deformation_rut[idx] + delta).min(MAX_RUT_DEPTH_M);
                if self.snow_depth[idx] > 0.0 {
                    self.snow_depth[idx] = (self.snow_depth[idx] - delta * 0.85).max(0.0);
                }
                modified += 1;
            }
        }

        modified
    }

    /// Apply thermal blast scorch: melts snow, evaporates puddles/wetness, and adds scorch.
    ///
    /// Returns the number of modified grid cells. Performs zero heap allocations.
    pub fn stamp_blast_scorch(
        &mut self,
        world_xz: [f32; 2],
        radius_m: f32,
        intensity: f32,
    ) -> usize {
        if !world_xz[0].is_finite()
            || !world_xz[1].is_finite()
            || !radius_m.is_finite()
            || !intensity.is_finite()
            || radius_m <= 0.0
            || intensity <= 0.0
        {
            return 0;
        }

        let intensity = clamp01(intensity);
        let Some((min_x, max_x, min_z, max_z)) = self.circle_cell_bounds(world_xz, radius_m) else {
            return 0;
        };

        let radius_sq = radius_m * radius_m;
        let inv_radius = 1.0 / radius_m;
        let mut modified = 0usize;

        for z in min_z..=max_z {
            let cell_z = self.world_origin_xz[1] + (z as f32 + 0.5) * self.cell_size_m;
            let dz = cell_z - world_xz[1];
            let dz_sq = dz * dz;
            let row_offset = z * self.width;

            for x in min_x..=max_x {
                let cell_x = self.world_origin_xz[0] + (x as f32 + 0.5) * self.cell_size_m;
                let dx = cell_x - world_xz[0];
                let dist_sq = dx * dx + dz_sq;
                if dist_sq >= radius_sq {
                    continue;
                }

                let r_norm = (dist_sq.sqrt() * inv_radius).clamp(0.0, 1.0);
                let weight = 1.0 - r_norm * r_norm;
                if weight <= 0.0 {
                    continue;
                }

                let idx = row_offset + x;
                let heat = intensity * weight;
                self.snow_depth[idx] = (self.snow_depth[idx] - heat * 0.50).max(0.0);
                self.wetness[idx] = (self.wetness[idx] - heat * 0.90).max(0.0);
                self.scorch[idx] = (self.scorch[idx] + heat).min(1.0);
                modified += 1;
            }
        }

        modified
    }

    /// Bilinearly sample synchronized visual, locomotion, and acoustic surface coupling at `world_xz`.
    ///
    /// Coordinates outside the grid clamp cleanly to the nearest border cell. Performs zero heap
    /// allocations.
    #[must_use]
    pub fn sample_coupling(
        &self,
        world_xz: [f32; 2],
        base_material: SurfaceMaterialType,
    ) -> SurfaceCouplingSample {
        let wx = sanitize_finite(world_xz[0], self.world_origin_xz[0]);
        let wz = sanitize_finite(world_xz[1], self.world_origin_xz[1]);

        let gx = ((wx - self.world_origin_xz[0]) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.width - 1) as f32);
        let gz = ((wz - self.world_origin_xz[1]) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.height - 1) as f32);

        let x0 = gx.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let i00 = z0 * self.width + x0;
        let i10 = z0 * self.width + x1;
        let i01 = z1 * self.width + x0;
        let i11 = z1 * self.width + x1;

        let bilerp = |grid: &[f32]| -> f32 {
            let a = lerp(grid[i00], grid[i10], tx);
            let b = lerp(grid[i01], grid[i11], tx);
            lerp(a, b, tz)
        };

        let wetness = clamp01(bilerp(&self.wetness));
        let snow_depth_m = bilerp(&self.snow_depth).clamp(0.0, MAX_SNOW_DEPTH_M);
        let deformation_depth_m = bilerp(&self.deformation_rut).clamp(0.0, MAX_RUT_DEPTH_M);
        let scorch = clamp01(bilerp(&self.scorch));

        // Standing puddles form above surface saturation and collect deeper inside carved ruts,
        // while a thick snow blanket absorbs/replaces open liquid puddles.
        let puddle_base = ((wetness - 0.5) / 0.5).clamp(0.0, 1.0) * 0.04;
        let rut_pool = wetness * deformation_depth_m * 0.35;
        let snow_suppress = 1.0 - (snow_depth_m / 0.05).clamp(0.0, 1.0);
        let puddle_depth_m = ((puddle_base + rut_pool) * snow_suppress).min(MAX_PUDDLE_DEPTH_M);

        // Dynamic wear latents directly consumable by InlineFntcMaterialEvaluator.
        let rust_latent = if base_material == SurfaceMaterialType::Metal {
            (wetness * 0.25).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wear_latents = DynamicWearLatents::new(wetness, scorch, rust_latent, 0.0);

        let (base_grip, base_drag, base_absorption, wet_grip_loss) = match base_material {
            SurfaceMaterialType::Asphalt => (1.00, 0.02, 0.08, 0.28),
            SurfaceMaterialType::DirtMud => (0.78, 0.15, 0.35, 0.38),
            SurfaceMaterialType::Grass => (0.74, 0.18, 0.55, 0.30),
            SurfaceMaterialType::SnowPack => (0.45, 0.32, 0.78, 0.15),
            SurfaceMaterialType::Metal => (0.85, 0.01, 0.04, 0.42),
        };

        let snow_cover = (snow_depth_m / 0.12).clamp(0.0, 1.0);
        let mut grip = base_grip * (1.0 - wet_grip_loss * wetness);
        grip *= 1.0 - (puddle_depth_m / MAX_PUDDLE_DEPTH_M).clamp(0.0, 1.0) * 0.25;
        grip = lerp(grip, 0.35, snow_cover * 0.85);
        grip *= 1.0 - (deformation_depth_m / MAX_RUT_DEPTH_M).clamp(0.0, 1.0) * 0.15;
        let tire_grip_multiplier = grip.clamp(0.15, 1.0);

        let mud_drag = match base_material {
            SurfaceMaterialType::DirtMud | SurfaceMaterialType::Grass => 0.28 * wetness,
            _ => 0.06 * wetness,
        };
        let snow_drag = (snow_depth_m / 0.30).clamp(0.0, 1.0) * 0.55;
        let puddle_drag = (puddle_depth_m / 0.10).clamp(0.0, 1.0) * 0.22;
        let rut_drag = (deformation_depth_m / 0.40).clamp(0.0, 1.0) * 0.20;
        let footstep_drag =
            (base_drag + mud_drag + snow_drag + puddle_drag + rut_drag).clamp(0.0, 1.0);

        let mut absorption = match base_material {
            SurfaceMaterialType::Asphalt | SurfaceMaterialType::Metal => lerp(
                base_absorption,
                (base_absorption * 0.7).max(0.02),
                wetness * 0.5,
            ),
            SurfaceMaterialType::DirtMud | SurfaceMaterialType::Grass => lerp(
                base_absorption,
                (base_absorption + 0.12).min(0.95),
                wetness * 0.5,
            ),
            SurfaceMaterialType::SnowPack => lerp(base_absorption, 0.65, wetness * 0.4),
        };
        let snow_absorb = (snow_depth_m / 0.15).clamp(0.0, 1.0);
        absorption = lerp(absorption, 0.88, snow_absorb);
        let acoustic_absorption = absorption.clamp(0.0, 1.0);

        let surface_sound_tag =
            select_sound_tag(base_material, wetness, puddle_depth_m, snow_depth_m, scorch);

        SurfaceCouplingSample {
            wear_latents,
            deformation_depth_m,
            snow_depth_m,
            puddle_depth_m,
            tire_grip_multiplier,
            footstep_drag,
            acoustic_absorption,
            surface_sound_tag,
        }
    }

    fn circle_cell_bounds(
        &self,
        world_xz: [f32; 2],
        radius_m: f32,
    ) -> Option<(usize, usize, usize, usize)> {
        let inv_cell = 1.0 / self.cell_size_m;
        let min_x_f = ((world_xz[0] - radius_m - self.world_origin_xz[0]) * inv_cell).floor();
        let max_x_f = ((world_xz[0] + radius_m - self.world_origin_xz[0]) * inv_cell).floor();
        let min_z_f = ((world_xz[1] - radius_m - self.world_origin_xz[1]) * inv_cell).floor();
        let max_z_f = ((world_xz[1] + radius_m - self.world_origin_xz[1]) * inv_cell).floor();

        let max_valid_x = (self.width - 1) as f32;
        let max_valid_z = (self.height - 1) as f32;

        if max_x_f < 0.0 || min_x_f > max_valid_x || max_z_f < 0.0 || min_z_f > max_valid_z {
            return None;
        }

        let min_x = min_x_f.max(0.0) as usize;
        let max_x = max_x_f.min(max_valid_x) as usize;
        let min_z = min_z_f.max(0.0) as usize;
        let max_z = max_z_f.min(max_valid_z) as usize;
        Some((min_x, max_x, min_z, max_z))
    }
}

#[inline]
fn select_sound_tag(
    base_material: SurfaceMaterialType,
    wetness: f32,
    puddle_depth_m: f32,
    snow_depth_m: f32,
    scorch: f32,
) -> &'static str {
    if snow_depth_m >= 0.02
        || (base_material == SurfaceMaterialType::SnowPack
            && puddle_depth_m < 0.005
            && scorch < 0.5)
    {
        return "snow_crunch";
    }
    if puddle_depth_m >= 0.005 {
        return "puddle_splash";
    }
    if scorch >= 0.5 {
        return "charred_ash";
    }
    if wetness >= 0.25 {
        return match base_material {
            SurfaceMaterialType::Asphalt => "wet_asphalt",
            SurfaceMaterialType::DirtMud => "wet_mud",
            SurfaceMaterialType::Grass => "wet_grass",
            SurfaceMaterialType::SnowPack => "slush_snow",
            SurfaceMaterialType::Metal => "wet_metal",
        };
    }
    match base_material {
        SurfaceMaterialType::Asphalt => "dry_asphalt",
        SurfaceMaterialType::DirtMud => "dry_dirt",
        SurfaceMaterialType::Grass => "dry_grass",
        SurfaceMaterialType::SnowPack => "snow_crunch",
        SurfaceMaterialType::Metal => "dry_metal",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_microframe::InlineFntcMaterialEvaluator;
    use crate::ntc::{
        CH_AO, CH_DIFFUSE_B, CH_DIFFUSE_G, CH_DIFFUSE_R, CH_METALNESS, CH_NORMAL_Z, CH_ROUGHNESS,
        FntcHeader, FntcMlpWeights, MLP_IN_DIM,
    };

    fn make_test_fntc_evaluator() -> InlineFntcMaterialEvaluator {
        let mut weights = FntcMlpWeights::zeros();
        weights.b2[CH_AO] = 0.95;
        weights.b2[CH_DIFFUSE_R] = 0.52;
        weights.b2[CH_DIFFUSE_G] = 0.50;
        weights.b2[CH_DIFFUSE_B] = 0.48;
        weights.b2[CH_METALNESS] = 0.05;
        weights.b2[CH_NORMAL_Z] = 1.0;
        weights.b2[CH_ROUGHNESS] = 0.72;

        let header = FntcHeader::new_pbr13(2048, 2048, 12);
        InlineFntcMaterialEvaluator::new(header, weights).expect("valid test fntc evaluator")
    }

    #[test]
    fn rain_and_snow_modulate_fntc_wear_grip_and_acoustic_absorption() {
        let mut field = DeformableSurfaceField::new(32, 32, 0.5, [-8.0, -8.0]);
        let mut evaluator = make_test_fntc_evaluator();
        let probe = [0.0, 0.0];
        let uv = [0.5, 0.5];
        let latent = [0.0f32; MLP_IN_DIM];

        // Baseline dry asphalt.
        let dry_sample = field.sample_coupling(probe, SurfaceMaterialType::Asphalt);
        assert_eq!(dry_sample.surface_sound_tag, "dry_asphalt");
        assert!(dry_sample.tire_grip_multiplier > 0.95);
        assert!(dry_sample.acoustic_absorption < 0.15);
        let dry_pbr = evaluator.evaluate_inline(uv, latent, dry_sample.wear_latents);

        // Heavy rain builds wetness & puddles, lowers FNTC roughness and tire grip.
        for _ in 0..40 {
            field.step_weather(0.1, WeatherCondition::Rain { intensity: 1.0 });
        }
        let rain_sample = field.sample_coupling(probe, SurfaceMaterialType::Asphalt);
        assert!(rain_sample.wear_latents.wetness > 0.8);
        assert!(rain_sample.puddle_depth_m >= 0.01);
        assert_eq!(rain_sample.surface_sound_tag, "puddle_splash");
        assert!(rain_sample.tire_grip_multiplier < dry_sample.tire_grip_multiplier * 0.75);

        let rain_pbr = evaluator.evaluate_inline(uv, latent, rain_sample.wear_latents);
        assert!(
            rain_pbr.roughness < dry_pbr.roughness * 0.5,
            "rain wetness must glossify inline FNTC roughness (dry={}, wet={})",
            dry_pbr.roughness,
            rain_pbr.roughness
        );
        assert!(
            rain_pbr.diffuse[0] < dry_pbr.diffuse[0],
            "rain wetness must darken inline FNTC diffuse albedo"
        );

        // Clear skies evaporate wetness back toward dry.
        for _ in 0..100 {
            field.step_weather(0.2, WeatherCondition::Clear);
        }
        let dried_sample = field.sample_coupling(probe, SurfaceMaterialType::Asphalt);
        assert!(dried_sample.wear_latents.wetness < 0.05);
        assert_eq!(dried_sample.surface_sound_tag, "dry_asphalt");

        // Blizzard blankets the surface in snow, boosting acoustic absorption and footstep drag.
        for _ in 0..40 {
            field.step_weather(
                0.1,
                WeatherCondition::Blizzard {
                    intensity: 1.0,
                    wind: Vec3::new(15.0, 0.0, 5.0),
                },
            );
        }
        let snow_sample = field.sample_coupling(probe, SurfaceMaterialType::Asphalt);
        assert!(snow_sample.snow_depth_m > 0.15);
        assert_eq!(snow_sample.surface_sound_tag, "snow_crunch");
        assert!(
            snow_sample.acoustic_absorption > 0.75,
            "snowpack must strongly absorb sound, got {}",
            snow_sample.acoustic_absorption
        );
        assert!(snow_sample.footstep_drag > dry_sample.footstep_drag + 0.25);
        assert!(snow_sample.tire_grip_multiplier < 0.5);
    }

    #[test]
    fn tire_stamp_deforms_snow_and_blast_scorch_melts_snow_zero_realloc() {
        let mut field = DeformableSurfaceField::new(48, 48, 0.25, [-6.0, -6.0]);
        let initial_caps = field.buffer_capacities();
        let initial_ptrs = (
            field.wetness_grid().as_ptr(),
            field.snow_depth_grid().as_ptr(),
            field.deformation_rut_grid().as_ptr(),
            field.scorch_grid().as_ptr(),
        );

        // Accumulate snow & some rain-free snowpack.
        for _ in 0..50 {
            field.step_weather(0.1, WeatherCondition::Snow { intensity: 1.0 });
        }
        let center = [0.0, 0.0];
        let before_tire = field.sample_coupling(center, SurfaceMaterialType::DirtMud);
        assert!(before_tire.snow_depth_m > 0.12);
        assert!(before_tire.deformation_depth_m < 1e-4);

        // Stamp a tire rut: carves deformation_rut and compresses snow_depth.
        let tire_cells = field.stamp_footprint_or_tire(center, 0.75, 0.12);
        assert!(tire_cells > 0);

        let after_tire = field.sample_coupling(center, SurfaceMaterialType::DirtMud);
        assert!(
            after_tire.deformation_depth_m > 0.08,
            "expected carved rut depth > 0.08m, got {}",
            after_tire.deformation_depth_m
        );
        assert!(
            after_tire.snow_depth_m < before_tire.snow_depth_m - 0.05,
            "tire stamp must compress snow depth (before={}, after={})",
            before_tire.snow_depth_m,
            after_tire.snow_depth_m
        );

        // Also wet the field slightly with storm before blast scorch, then blast scorch melts snow
        // and evaporates wetness while adding scorch wear latents.
        field.step_weather(
            1.0,
            WeatherCondition::Storm {
                intensity: 0.8,
                wind: Vec3::new(10.0, 0.0, 0.0),
            },
        );
        let before_blast = field.sample_coupling(center, SurfaceMaterialType::DirtMud);
        assert!(before_blast.wear_latents.wetness > 0.1);

        let scorch_cells = field.stamp_blast_scorch(center, 1.25, 1.0);
        assert!(scorch_cells > 0);

        let after_blast = field.sample_coupling(center, SurfaceMaterialType::DirtMud);
        assert!(
            after_blast.snow_depth_m < 1e-4,
            "blast scorch must melt snow at epicenter, got {}",
            after_blast.snow_depth_m
        );
        assert!(
            after_blast.wear_latents.wetness < before_blast.wear_latents.wetness,
            "blast scorch must evaporate wetness"
        );
        assert!(
            after_blast.wear_latents.scorch > 0.85,
            "blast scorch must populate wear_latents.scorch, got {}",
            after_blast.wear_latents.scorch
        );
        assert_eq!(after_blast.surface_sound_tag, "charred_ash");

        // Feed scorched wear latents directly into InlineFntcMaterialEvaluator to verify ember glow.
        let mut evaluator = make_test_fntc_evaluator();
        let scorched_pbr =
            evaluator.evaluate_inline([0.25, 0.75], [0.0; MLP_IN_DIM], after_blast.wear_latents);
        assert!(
            scorched_pbr.emissive[0] > 0.1,
            "high scorch latent must trigger ember emissive glow in InlineFntcMaterialEvaluator"
        );

        // Verify zero heap reallocations occurred across all weather and deformation steps.
        assert_eq!(field.buffer_capacities(), initial_caps);
        assert_eq!(
            (
                field.wetness_grid().as_ptr(),
                field.snow_depth_grid().as_ptr(),
                field.deformation_rut_grid().as_ptr(),
                field.scorch_grid().as_ptr(),
            ),
            initial_ptrs
        );
    }
}
