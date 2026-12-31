// SPDX-License-Identifier: MPL-2.0
//! Single-authority water gameplay contract bound directly to **`neptune v0.3.0`**
//! (`neptune::water::{OceanWaveField, WaterSample}` + `neptune::vapor::FluidSprayVolumeParams`).
//!
//! Neptune owns real 3-cascade JONSWAP/Gerstner surface height, analytical surface normals,
//! Jacobian crest foam, orbital velocity, and volumetric spray/vapor extinction parameters;
//! this module injects gameplay events directly into that shared Neptune domain:
//! - **Harmonic Cymatics** (Good Vibe concert/shield pulse damps Neptune wave energy locally)
//! - **Voltekka Steam Flash** (plasma beam over water raises a volumetric steam wall evaluated
//!   with Neptune's `FluidSprayVolumeParams::k_ext` Beer-Lambert optical thickness)
//! - **Dam-Break Flood Surge** (smashing Waldaria's slaver log-jam sends a real surge downstream)
//! - **Coral Crown Tide Phase** (low tide exposes sunken Echo Relay wrecks)

use bevy_math::Vec3;
use neptune::vapor::FluidSprayVolumeParams;
use neptune::water::{OceanWaveField, WaterCascadeConfig, WaterSample};
use serde::{Deserialize, Serialize};

fn default_biome() -> WaterBiomeKind {
    WaterBiomeKind::CoastalPierOcean
}

fn default_one() -> f32 {
    1.0
}

fn default_wind_speed() -> f32 {
    12.0
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaterBiomeKind {
    #[default]
    CoastalPierOcean,
    AhtoDeepOcean,
    WaldariaRiverRapids,
    CoralCrownTidalBay,
    SannoFallsPlunge,
    StarlightPoolRink,
}

/// Active **Harmonic Cymatics** calming ring injected into Neptune's surface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CymaticPulse {
    pub origin: [f32; 3],
    pub radius_m: f32,
    pub damping: f32,
    pub ttl_secs: f32,
}

/// Active **Voltekka Steam Flash** wall boiled off a water surface.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteamFlashWall {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub width_m: f32,
    pub ttl_secs: f32,
}

/// Full Neptune-backed water surface & volumetric vapor sample at `(x, z, time_s)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarlightWaterSurfaceSample {
    /// World-space surface elevation in meters (including tide & dam-break surge).
    pub height_m: f32,
    /// Analytical unit upward surface normal from `neptune::OceanWaveField`.
    pub normal: Vec3,
    /// 3D Gerstner wave displacement from `neptune::OceanWaveField`.
    pub displacement: Vec3,
    /// Surface orbital particle velocity (m/s) from `neptune::OceanWaveField`.
    pub orbital_velocity: Vec3,
    /// Horizontal Jacobian determinant (`< 1.0` at compressed crests).
    pub jacobian: f32,
    /// Crest whitecap foam intensity in `0.0..=1.0`.
    pub foam: f32,
    /// Active Harmonic Cymatics wave-energy multiplier (`0.05..=1.0`).
    pub cymatic_damping_scale: f32,
    /// Voltekka steam-flash optical thickness `tau` at `(x, z)` (`0.0` outside steam walls).
    pub steam_vapor_density: f32,
    /// Beer-Lambert steam opacity `1 - exp(-k_ext * tau)` computed via `neptune::FluidSprayVolumeParams`.
    pub steam_optical_opacity: f32,
    /// True when the steam wall optically obscures targeting at `(x, z)`.
    pub is_obscured_by_steam: bool,
}

/// Authoritative per-world water event ledger bound to `neptune` wave & vapor solvers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WaterGameplayState {
    pub cymatic_pulses: Vec<CymaticPulse>,
    pub steam_walls: Vec<SteamFlashWall>,
    pub waldaria_dam_broken: bool,
    pub waldaria_surge_progress: f32,
    /// `0.0` = low tide (wrecks exposed), `1.0` = high tide (submerged).
    pub coral_crown_tide: f32,
    pub tide_clock_secs: f32,
    /// Pier stability (`1.0` intact, `0.0` collapsed into surf).
    pub coastal_pier_integrity: f32,
    /// Active planetary water biome controlling the `neptune::OceanWaveField` preset.
    #[serde(default = "default_biome")]
    pub active_biome: WaterBiomeKind,
    /// Global swell amplitude multiplier forwarded into `neptune::OceanWaveField::swell_scale`.
    #[serde(default = "default_one")]
    pub neptune_swell_scale: f32,
    /// Global choppiness multiplier forwarded into `neptune::OceanWaveField::choppiness`.
    #[serde(default = "default_one")]
    pub neptune_choppiness: f32,
    /// Surface wind speed (m/s) forwarded into `neptune::OceanWaveField::wind_speed`.
    #[serde(default = "default_wind_speed")]
    pub neptune_wind_speed: f32,
}

impl WaterGameplayState {
    pub fn new() -> Self {
        Self {
            coastal_pier_integrity: 1.0,
            active_biome: WaterBiomeKind::CoastalPierOcean,
            neptune_swell_scale: 1.0,
            neptune_choppiness: 1.0,
            neptune_wind_speed: 12.0,
            ..Self::default()
        }
    }

    /// Creates a water state configured for a specific planetary [`WaterBiomeKind`].
    #[must_use]
    pub fn for_biome(biome: WaterBiomeKind) -> Self {
        let mut state = Self::new();
        state.set_biome(biome);
        state
    }

    /// Switches the active planetary water biome and tunes baseline Neptune wind/swell parameters.
    pub fn set_biome(&mut self, biome: WaterBiomeKind) {
        self.active_biome = biome;
        match biome {
            WaterBiomeKind::CoastalPierOcean => {
                self.neptune_swell_scale = 1.0;
                self.neptune_choppiness = 1.05;
                self.neptune_wind_speed = 15.0;
            }
            WaterBiomeKind::AhtoDeepOcean => {
                self.neptune_swell_scale = 1.15;
                self.neptune_choppiness = 0.95;
                self.neptune_wind_speed = 13.5;
            }
            WaterBiomeKind::WaldariaRiverRapids => {
                self.neptune_swell_scale = 0.65;
                self.neptune_choppiness = 1.25;
                self.neptune_wind_speed = 10.0;
            }
            WaterBiomeKind::CoralCrownTidalBay => {
                self.neptune_swell_scale = 0.75;
                self.neptune_choppiness = 0.75;
                self.neptune_wind_speed = 6.5;
            }
            WaterBiomeKind::SannoFallsPlunge => {
                self.neptune_swell_scale = 0.85;
                self.neptune_choppiness = 1.15;
                self.neptune_wind_speed = 9.0;
            }
            WaterBiomeKind::StarlightPoolRink => {
                self.neptune_swell_scale = 0.25;
                self.neptune_choppiness = 0.40;
                self.neptune_wind_speed = 3.5;
            }
        }
    }

    /// Builds a real `neptune::water::OceanWaveField` configured from the active biome,
    /// tide phase, and Waldaria dam-break flood surge.
    #[must_use]
    pub fn neptune_wave_field(&self) -> OceanWaveField {
        let mut field = match self.active_biome {
            WaterBiomeKind::CoastalPierOcean => OceanWaveField::surf_barrel(),
            WaterBiomeKind::AhtoDeepOcean => OceanWaveField::default(),
            WaterBiomeKind::CoralCrownTidalBay => {
                let mut f = OceanWaveField::calm_lagoon();
                // Coral Crown tide lifts mean sea level up to +1.85 m at high tide.
                f.base_level = self.coral_crown_tide * 1.85;
                f
            }
            WaterBiomeKind::WaldariaRiverRapids => {
                let mut f = OceanWaveField::default();
                f.cascades = [
                    WaterCascadeConfig {
                        direction: bevy_math::Vec2::new(0.0, -1.0),
                        wavelength: 14.0,
                        amplitude: 0.38,
                        steepness: 0.65,
                        phase_offset: 0.0,
                        jonswap_gamma: 3.1,
                    },
                    WaterCascadeConfig {
                        direction: bevy_math::Vec2::new(0.35, -0.94),
                        wavelength: 6.5,
                        amplitude: 0.16,
                        steepness: 0.52,
                        phase_offset: 1.2,
                        jonswap_gamma: 2.6,
                    },
                    WaterCascadeConfig {
                        direction: bevy_math::Vec2::new(-0.45, -0.89),
                        wavelength: 3.2,
                        amplitude: 0.08,
                        steepness: 0.45,
                        phase_offset: 2.4,
                        jonswap_gamma: 2.0,
                    },
                ];
                if self.waldaria_dam_broken {
                    // Dam-break surge adds flood crest height and energized rapids chop!
                    f.base_level += self.waldaria_surge_progress * 2.4;
                }
                f
            }
            WaterBiomeKind::SannoFallsPlunge => {
                let mut f = OceanWaveField::calm_lagoon();
                f.cascades[0].amplitude = 0.28;
                f.cascades[1].amplitude = 0.14;
                f
            }
            WaterBiomeKind::StarlightPoolRink => OceanWaveField::calm_lagoon(),
        };

        let surge_boost = if self.waldaria_dam_broken {
            1.0 + 0.65 * self.waldaria_surge_progress
        } else {
            1.0
        };
        field.swell_scale = (self.neptune_swell_scale.max(0.0)) * surge_boost;
        field.choppiness = self.neptune_choppiness.clamp(0.0, 2.0);
        field.wind_speed = self.neptune_wind_speed.max(0.5);
        field
    }

    /// Builds real `neptune::vapor::FluidSprayVolumeParams` tuned for the active biome and
    /// energized by any active Voltekka steam flash walls.
    #[must_use]
    pub fn neptune_vapor_params(&self) -> FluidSprayVolumeParams {
        let mut params = FluidSprayVolumeParams::default();
        if matches!(
            self.active_biome,
            WaterBiomeKind::CoastalPierOcean
                | WaterBiomeKind::AhtoDeepOcean
                | WaterBiomeKind::CoralCrownTidalBay
        ) {
            params.k_ext = 0.78;
            params.k_sun = 0.62;
            params.phase_g = 0.68;
            params.powder_k = 1.65;
        }
        if !self.steam_walls.is_empty() {
            // Superheated Voltekka steam walls thicken volumetric optical extinction.
            let boost = 1.0 + 0.45 * (self.steam_walls.len().min(4) as f32);
            params.k_ext *= boost;
            params.k_sun *= boost;
            params.powder_k = (params.powder_k * 1.15).min(3.5);
        }
        params
    }

    /// Evaluates real multi-wave height, analytical surface normal, Cymatic harmonic damping,
    /// and Voltekka steam-flash volumetric vapor density at world `(x, z)` and `time_s` via `neptune`.
    #[must_use]
    pub fn sample_water_surface(&self, x: f32, z: f32, time_s: f32) -> StarlightWaterSurfaceSample {
        let pos = Vec3::new(x, 0.0, z);
        let cymatic_scale = self.wave_energy_scale_at(pos);

        let mut field = self.neptune_wave_field();
        field.swell_scale *= cymatic_scale;
        let sample: WaterSample = field.sample_surface(x, z, time_s);

        let vapor_params = self.neptune_vapor_params();
        let steam_vapor_density = self.steam_vapor_density_at(pos);
        let steam_optical_opacity = if steam_vapor_density > 0.0 {
            1.0 - (-vapor_params.k_ext * steam_vapor_density).exp()
        } else {
            0.0
        };

        StarlightWaterSurfaceSample {
            height_m: sample.height,
            normal: sample.normal,
            displacement: sample.displacement,
            orbital_velocity: sample.orbital_velocity,
            jacobian: sample.jacobian,
            foam: sample.foam,
            cymatic_damping_scale: cymatic_scale,
            steam_vapor_density,
            steam_optical_opacity,
            is_obscured_by_steam: steam_optical_opacity >= 0.45 || self.is_obscured_by_steam(pos),
        }
    }

    /// Evaluates smooth radial-Gaussian Voltekka steam-flash vapor optical depth `tau` at `pos`.
    #[must_use]
    pub fn steam_vapor_density_at(&self, pos: Vec3) -> f32 {
        let mut tau = 0.0_f32;
        for wall in &self.steam_walls {
            let start = Vec3::from_array(wall.start);
            let end = Vec3::from_array(wall.end);
            let ab = end - start;
            let len_sq = ab.length_squared();
            let t = if len_sq > 1e-4 {
                ((pos - start).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = start + ab * t;
            let dist = pos.distance(closest);
            let half_w = (wall.width_m * 0.5).max(0.5);
            if dist <= half_w * 1.75 {
                let norm_d = dist / half_w;
                let ttl_fade = (wall.ttl_secs / 9.0).clamp(0.0, 1.0);
                tau += 2.8 * (-norm_d * norm_d * 1.4).exp() * ttl_fade;
            }
        }
        tau
    }

    pub fn emit_cymatic_calming_pulse(&mut self, origin: Vec3, good_vibe_scale: f32) {
        let scale = good_vibe_scale.clamp(0.5, 2.0);
        self.cymatic_pulses.push(CymaticPulse {
            origin: origin.to_array(),
            radius_m: 18.0 * scale,
            damping: (0.65 * scale).clamp(0.0, 0.95),
            ttl_secs: 6.0 * scale,
        });
    }

    pub fn trigger_voltekka_steam_flash(&mut self, start: Vec3, end: Vec3) {
        self.steam_walls.push(SteamFlashWall {
            start: start.to_array(),
            end: end.to_array(),
            width_m: 12.0,
            ttl_secs: 9.0,
        });
    }

    pub fn break_waldaria_log_jam(&mut self) {
        self.waldaria_dam_broken = true;
    }

    pub fn damage_coastal_pier(&mut self, fraction: f32) {
        self.coastal_pier_integrity =
            (self.coastal_pier_integrity - fraction.max(0.0)).clamp(0.0, 1.0);
    }

    /// Wave damping multiplier (`0.05..=1.0`) fed to Neptune / evacuation AI at `pos`.
    pub fn wave_energy_scale_at(&self, pos: Vec3) -> f32 {
        let mut scale = 1.0_f32;
        for pulse in &self.cymatic_pulses {
            if pos.distance(Vec3::from_array(pulse.origin)) <= pulse.radius_m {
                scale *= 1.0 - pulse.damping;
            }
        }
        scale.clamp(0.05, 1.0)
    }

    /// Returns true if an active Voltekka Steam Flash wall occludes targeting at `pos`.
    pub fn is_obscured_by_steam(&self, pos: Vec3) -> bool {
        self.steam_walls.iter().any(|w| {
            let start = Vec3::from_array(w.start);
            let end = Vec3::from_array(w.end);
            let ab = end - start;
            let len_sq = ab.length_squared();
            let t = if len_sq > 1e-4 {
                ((pos - start).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = start + ab * t;
            pos.distance(closest) <= w.width_m * 0.5
        })
    }

    pub fn step(&mut self, dt: f32) {
        self.cymatic_pulses.retain_mut(|p| {
            p.ttl_secs -= dt;
            p.ttl_secs > 0.0
        });
        self.steam_walls.retain_mut(|w| {
            w.ttl_secs -= dt;
            w.ttl_secs > 0.0
        });
        if self.waldaria_dam_broken && self.waldaria_surge_progress < 1.0 {
            self.waldaria_surge_progress = (self.waldaria_surge_progress + dt * 0.08).min(1.0);
        }
        self.tide_clock_secs += dt;
        // 120s gentle tide cycle on Coral Crown.
        self.coral_crown_tide =
            0.5 - 0.5 * (self.tide_clock_secs * std::f32::consts::TAU / 120.0).cos();
    }

    /// True during low tide when sunken wrecks & Echo Relays become walkable/salvageable.
    pub fn wrecks_exposed(&self) -> bool {
        self.coral_crown_tide < 0.35
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neptune_sample_water_surface_computes_real_waves_normals_and_cymatic_damping() {
        let mut water = WaterGameplayState::for_biome(WaterBiomeKind::CoastalPierOcean);

        // Sample across a grid to verify real non-trivial multi-wave displacement & normals.
        let mut max_abs_height = 0.0_f32;
        let mut max_tilt = 0.0_f32;
        for ix in 0..8 {
            let x = (ix as f32) * 5.0;
            let s = water.sample_water_surface(x, 2.5, 1.75);
            assert!(s.normal.is_normalized());
            assert!(s.normal.y > 0.0);
            max_abs_height = max_abs_height.max(s.height_m.abs());
            max_tilt = max_tilt.max(1.0 - s.normal.y);
            assert!((s.cymatic_damping_scale - 1.0).abs() < 1e-5);
            assert_eq!(s.steam_vapor_density, 0.0);
        }
        assert!(
            max_abs_height > 0.25,
            "Neptune surf_barrel waves must have realistic vertical elevation, got {max_abs_height}"
        );
        assert!(
            max_tilt > 1e-4,
            "Neptune wave normals must tilt away from +Y on slopes"
        );

        // Emit a Good Vibe Harmonic Cymatics pulse and verify measurable wave amplitude damping!
        let probe_x = 10.0_f32;
        let probe_z = 2.5_f32;
        let before = water.sample_water_surface(probe_x, probe_z, 1.75);
        water.emit_cymatic_calming_pulse(Vec3::new(probe_x, 0.0, probe_z), 1.35);
        let after = water.sample_water_surface(probe_x, probe_z, 1.75);

        assert!(after.cymatic_damping_scale < 0.20);
        assert!(
            after.displacement.length() < before.displacement.length() * 0.25,
            "Cymatic calming pulse must suppress Neptune wave displacement: before={:?}, after={:?}",
            before.displacement,
            after.displacement
        );
        assert!(after.normal.y >= before.normal.y);
    }

    #[test]
    fn neptune_vapor_voltekka_steam_flash_computes_beer_lambert_opacity_and_biome_deltas() {
        let mut water = WaterGameplayState::for_biome(WaterBiomeKind::AhtoDeepOcean);
        let base_vapor = water.neptune_vapor_params();

        water.trigger_voltekka_steam_flash(Vec3::new(0.0, 0.0, 0.0), Vec3::new(30.0, 0.0, 0.0));
        let active_vapor = water.neptune_vapor_params();
        assert!(active_vapor.k_ext > base_vapor.k_ext);

        let inside = water.sample_water_surface(15.0, 1.0, 2.0);
        let outside = water.sample_water_surface(15.0, 40.0, 2.0);

        assert!(inside.steam_vapor_density > 2.0);
        assert!(inside.steam_optical_opacity > 0.75);
        assert!(inside.is_obscured_by_steam);
        assert_eq!(outside.steam_vapor_density, 0.0);
        assert_eq!(outside.steam_optical_opacity, 0.0);
        assert!(!outside.is_obscured_by_steam);

        // Waldaria dam break raises river surge elevation in Neptune wave field!
        let mut rapids = WaterGameplayState::for_biome(WaterBiomeKind::WaldariaRiverRapids);
        let pre_surge = rapids.neptune_wave_field().base_level;
        rapids.break_waldaria_log_jam();
        for _ in 0..120 {
            rapids.step(1.0 / 30.0);
        }
        let post_surge = rapids.neptune_wave_field().base_level;
        assert!(
            post_surge > pre_surge + 0.5,
            "Waldaria dam-break must raise Neptune river surge base level ({pre_surge} -> {post_surge})"
        );
    }
}
