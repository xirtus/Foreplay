// SPDX-License-Identifier: MPL-2.0
//! Unified Convergence Atmosphere, Volumetric Clouds & Stateless Weather (`MPL-2.0`).
//!
//! Implements Convergence Phase 3 foundations for Fernbank:
//! - [`WeatherPreset`] (`Clear`, `PartlyCloudy`, `Overcast`, `RainStorm`, `SnowSquall`,
//!   `GoldenHour`) and smooth [`AtmosphereState::lerp`] interpolation across all physical domains.
//! - **Hillaire-style spherical atmosphere optical depth & RGB transmittance**
//!   ([`HillaireAtmosphereParams`]) with Rayleigh, Mie aerosol, and Ozone absorption bands.
//! - **Perlin-Worley volumetric clouds & amortized panorama-cache reprojection**
//!   ([`VolumetricCloudParams`], [`PanoramaCacheSchedule`]).
//! - **Stateless vertex-shader `mod()` precipitation** ([`PrecipitationParams`]) supporting
//!   100,000 rain/snow/dust particles in 1 instanced draw call with zero CPU per-frame particle
//!   loops.
//! - **Interpolated PBR surface wetness, roughness, porosity & puddle response**
//!   ([`SurfaceWeatherPbrResponse`]) coupled cleanly to [`crate::weather_surface::WeatherCondition`].
//! - **Unified WGSL shader ([`ATMOSPHERE_WEATHER_WGSL`])** containing both
//!   `cs_atmosphere_panorama` and `vs_stateless_precip` / `fs_stateless_precip`, validated on live
//!   Metal `wgpu 30` via [`validate_atmosphere_pipelines_on_device`].

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::weather_surface::WeatherCondition;
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};

mod gaussian_air;

pub use gaussian_air::{
    GAUSSIAN_AIR_WGSL, GAUSSIAN_AIR_WGSL_MAX_SORTED_HITS, GAUSSIAN_AIR_SUPPORT_SIGMA,
    GaussianAirBatchStats, GaussianAirForcing, GaussianAirLight, GaussianAirOptics,
    GaussianAirPacketGpu, GaussianAirRay, GaussianAirRayGpu, GaussianAirTransport,
    GaussianAirUniforms, MAX_HG_ANISOTROPY, MAX_SORTED_HITS_PER_RAY,
    eval_gaussian_air_ray_batch, henyey_greenstein_phase,
};

/// Maximum stateless precipitation particle instances rendered in a single GPU draw call.
pub const MAX_STATELESS_PRECIP_PARTICLES: u32 = 100_000;

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_vec3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

#[inline]
fn normalize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1e-8 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

/// Deterministic Euclidean modulo matching WGSL `wrap_mod(x, m) = x - m * floor(x / m)`.
#[inline]
fn wrap_mod(x: f32, m: f32) -> f32 {
    x - m * (x / m).floor()
}

/// Deterministic 3D hash in `[0.0, 1.0)` matching WGSL `hash3_u32(id)` bit-for-bit.
#[inline]
fn hash3_u32(id: u32) -> [f32; 3] {
    let mut h1 = id.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    h1 = ((h1 >> ((h1 >> 28).wrapping_add(4))) ^ h1).wrapping_mul(277_803_737);
    h1 ^= h1 >> 22;

    let mut h2 = id
        .wrapping_add(0x9E37_79B9)
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    h2 = ((h2 >> ((h2 >> 28).wrapping_add(4))) ^ h2).wrapping_mul(277_803_737);
    h2 ^= h2 >> 22;

    let mut h3 = id
        .wrapping_add(0x517C_C1B7)
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    h3 = ((h3 >> ((h3 >> 28).wrapping_add(4))) ^ h3).wrapping_mul(277_803_737);
    h3 ^= h3 >> 22;

    const INV_24: f32 = 1.0 / 16_777_216.0;
    [
        ((h1 >> 8) as f32) * INV_24,
        ((h2 >> 8) as f32) * INV_24,
        ((h3 >> 8) as f32) * INV_24,
    ]
}

// ============================================================================
// 1. Weather Presets & Sub-Descriptors
// ============================================================================

/// High-level meteorological & lighting presets for Fernbank's unified atmosphere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherPreset {
    /// Crisp midday clear sky with low aerosol turbidity and dry ground.
    #[default]
    Clear,
    /// Scattered cumulus clouds with bright sunlit breaks.
    PartlyCloudy,
    /// Dense stratus overcast deck with diffused zenith lighting.
    Overcast,
    /// Heavy wind-driven rainfall with wet/puddled PBR surfaces and dark storm clouds.
    RainStorm,
    /// Cold wind-driven snow squall with drifting snowflakes and frosted surfaces.
    SnowSquall,
    /// Low-elevation warm sunset/sunrise scattering through high atmospheric airmass.
    GoldenHour,
}

/// Active stateless precipitation particle type rendered by `vs_stateless_precip`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrecipitationKind {
    /// No active precipitation particles.
    #[default]
    None = 0,
    /// Velocity-aligned rain streaks.
    Rain = 1,
    /// Tumbling low-velocity snowflakes.
    Snow = 2,
    /// Wind-borne atmospheric dust motes / sand.
    Dust = 3,
}

impl PrecipitationKind {
    /// Numeric discriminant packed into [`GpuAtmosphereUniforms`].
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Rain => 1,
            Self::Snow => 2,
            Self::Dust => 3,
        }
    }
}

/// Hillaire (2020) spherical-atmosphere physical scattering & absorption parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HillaireAtmosphereParams {
    /// Planetary surface radius in kilometers (Earth = `6360.0`).
    pub planet_radius_km: f32,
    /// Top-of-atmosphere radius in kilometers (Earth = `6460.0`).
    pub atmosphere_radius_km: f32,
    /// Rayleigh scattering coefficients at sea level in `km^-1` (`[R, G, B]`).
    pub rayleigh_scattering_km: [f32; 3],
    /// Rayleigh exponential density scale height in km (`8.0`).
    pub rayleigh_scale_height_km: f32,
    /// Mie aerosol scattering coefficient at sea level in `km^-1`.
    pub mie_scattering_km: f32,
    /// Mie aerosol absorption coefficient at sea level in `km^-1`.
    pub mie_absorption_km: f32,
    /// Mie exponential density scale height in km (`1.2`).
    pub mie_scale_height_km: f32,
    /// Henyey-Greenstein Mie forward-scattering anisotropy `g` in `[0.0, 0.99]`.
    pub mie_anisotropy_g: f32,
    /// Stratospheric ozone absorption coefficients in `km^-1` (`[R, G, B]`).
    pub ozone_absorption_km: [f32; 3],
    /// Average planetary ground albedo for multi-scattering bounce approximation.
    pub ground_albedo: [f32; 3],
}

impl Default for HillaireAtmosphereParams {
    fn default() -> Self {
        Self {
            planet_radius_km: 6360.0,
            atmosphere_radius_km: 6460.0,
            rayleigh_scattering_km: [5.802e-3, 13.558e-3, 33.1e-3],
            rayleigh_scale_height_km: 8.0,
            mie_scattering_km: 3.996e-3,
            mie_absorption_km: 4.4e-3,
            mie_scale_height_km: 1.2,
            mie_anisotropy_g: 0.8,
            ozone_absorption_km: [0.65e-3, 1.881e-3, 0.085e-3],
            ground_albedo: [0.22, 0.25, 0.20],
        }
    }
}

impl HillaireAtmosphereParams {
    /// Linearly interpolate two Hillaire atmosphere configurations.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            planet_radius_km: lerp_f32(a.planet_radius_km, b.planet_radius_km, t),
            atmosphere_radius_km: lerp_f32(a.atmosphere_radius_km, b.atmosphere_radius_km, t),
            rayleigh_scattering_km: lerp_vec3(
                a.rayleigh_scattering_km,
                b.rayleigh_scattering_km,
                t,
            ),
            rayleigh_scale_height_km: lerp_f32(
                a.rayleigh_scale_height_km,
                b.rayleigh_scale_height_km,
                t,
            ),
            mie_scattering_km: lerp_f32(a.mie_scattering_km, b.mie_scattering_km, t),
            mie_absorption_km: lerp_f32(a.mie_absorption_km, b.mie_absorption_km, t),
            mie_scale_height_km: lerp_f32(a.mie_scale_height_km, b.mie_scale_height_km, t),
            mie_anisotropy_g: lerp_f32(a.mie_anisotropy_g, b.mie_anisotropy_g, t).clamp(0.0, 0.99),
            ozone_absorption_km: lerp_vec3(a.ozone_absorption_km, b.ozone_absorption_km, t),
            ground_albedo: lerp_vec3(a.ground_albedo, b.ground_albedo, t),
        }
    }

    /// Ray-sphere intersection distance from `radius` along a ray with zenith cosine `cos_zenith`
    /// to the top of the atmosphere (`atmosphere_radius_km`).
    #[must_use]
    pub fn distance_to_atmosphere_top_km(&self, altitude_km: f32, cos_zenith: f32) -> f32 {
        let r = self.planet_radius_km + altitude_km.max(0.0);
        let r_top = self.atmosphere_radius_km.max(self.planet_radius_km + 1.0);
        let mu = cos_zenith.clamp(-1.0, 1.0);
        let disc = (r * r * (mu * mu - 1.0) + r_top * r_top).max(0.0);
        (-r * mu + disc.sqrt()).max(0.0)
    }

    /// Numerically integrate Hillaire optical depth `(rayleigh_od, mie_od, ozone_od)` from
    /// `altitude_km` to the top of the atmosphere along zenith cosine `cos_zenith`.
    #[must_use]
    pub fn optical_depth_to_space(&self, altitude_km: f32, cos_zenith: f32) -> (f32, f32, f32) {
        const STEPS: usize = 32;
        let r0 = self.planet_radius_km + altitude_km.max(0.0);
        let mu = cos_zenith.clamp(-1.0, 1.0);
        let dist = self.distance_to_atmosphere_top_km(altitude_km, mu);
        if dist <= 1e-5 {
            return (0.0, 0.0, 0.0);
        }

        let ds = dist / STEPS as f32;
        let h_r = self.rayleigh_scale_height_km.max(0.1);
        let h_m = self.mie_scale_height_km.max(0.1);

        let mut od_r = 0.0_f32;
        let mut od_m = 0.0_f32;
        let mut od_o = 0.0_f32;

        for i in 0..STEPS {
            let s = (i as f32 + 0.5) * ds;
            let r_s = (r0 * r0 + s * s + 2.0 * r0 * s * mu).max(0.0).sqrt();
            let h = (r_s - self.planet_radius_km).max(0.0);

            od_r += (-h / h_r).exp() * ds;
            od_m += (-h / h_m).exp() * ds;
            // Hillaire tent ozone layer peaking at 25 km with ±15 km width
            let ozone_density = (1.0 - (h - 25.0).abs() / 15.0).max(0.0);
            od_o += ozone_density * ds;
        }

        (od_r, od_m, od_o)
    }

    /// Evaluate RGB Beer-Lambert atmospheric transmittance `T(altitude, cos_zenith)` in `(0.0, 1.0]`.
    #[must_use]
    pub fn transmittance_to_space(&self, altitude_km: f32, cos_zenith: f32) -> [f32; 3] {
        let (od_r, od_m, od_o) = self.optical_depth_to_space(altitude_km, cos_zenith);
        let mie_ext = (self.mie_scattering_km + self.mie_absorption_km).max(0.0);
        let tau_r = self.rayleigh_scattering_km[0] * od_r
            + mie_ext * od_m
            + self.ozone_absorption_km[0] * od_o;
        let tau_g = self.rayleigh_scattering_km[1] * od_r
            + mie_ext * od_m
            + self.ozone_absorption_km[1] * od_o;
        let tau_b = self.rayleigh_scattering_km[2] * od_r
            + mie_ext * od_m
            + self.ozone_absorption_km[2] * od_o;

        [
            (-tau_r.max(0.0)).exp().clamp(0.0, 1.0),
            (-tau_g.max(0.0)).exp().clamp(0.0, 1.0),
            (-tau_b.max(0.0)).exp().clamp(0.0, 1.0),
        ]
    }
}

/// Perlin-Worley volumetric cloud layer parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumetricCloudParams {
    /// Cloud sky coverage fraction in `[0.0, 1.0]`.
    pub coverage: f32,
    /// Cloud layer bottom altitude in meters (`>= 100.0`).
    pub base_altitude_m: f32,
    /// Cloud layer top altitude in meters (`> base_altitude_m`).
    pub top_altitude_m: f32,
    /// Cloud advection wind velocity `[vx, vy, vz]` in m/s.
    pub wind_velocity_mps: [f32; 3],
    /// High-frequency Worley billow erosion strength in `[0.0, 1.0]`.
    pub perlin_worley_erosion: f32,
    /// Extinction density multiplier (`>= 0.0`).
    pub density_scale: f32,
    /// Forward-scattering silver-lining boost around the solar disc.
    pub silver_lining_intensity: f32,
}

impl Default for VolumetricCloudParams {
    fn default() -> Self {
        Self {
            coverage: 0.35,
            base_altitude_m: 1500.0,
            top_altitude_m: 4200.0,
            wind_velocity_mps: [9.0, 0.0, 3.5],
            perlin_worley_erosion: 0.42,
            density_scale: 0.065,
            silver_lining_intensity: 0.65,
        }
    }
}

impl VolumetricCloudParams {
    /// Linearly interpolate volumetric cloud parameters.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let base = lerp_f32(a.base_altitude_m, b.base_altitude_m, t).max(100.0);
        let top = lerp_f32(a.top_altitude_m, b.top_altitude_m, t).max(base + 200.0);
        Self {
            coverage: lerp_f32(a.coverage, b.coverage, t).clamp(0.0, 1.0),
            base_altitude_m: base,
            top_altitude_m: top,
            wind_velocity_mps: lerp_vec3(a.wind_velocity_mps, b.wind_velocity_mps, t),
            perlin_worley_erosion: lerp_f32(a.perlin_worley_erosion, b.perlin_worley_erosion, t)
                .clamp(0.0, 1.0),
            density_scale: lerp_f32(a.density_scale, b.density_scale, t).max(0.0),
            silver_lining_intensity: lerp_f32(
                a.silver_lining_intensity,
                b.silver_lining_intensity,
                t,
            )
            .max(0.0),
        }
    }
}

/// Amortized sky/cloud panorama cache reprojection schedule.
///
/// Splits the full equirectangular sky+cloud panorama into `slices_per_cycle` horizontal bands so
/// only `1 / slices_per_cycle` of texels are raymarched each frame while temporal reprojection
/// keeps the full dome smooth.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanoramaCacheSchedule {
    /// Equirectangular panorama width in texels.
    pub panorama_width: u32,
    /// Equirectangular panorama height in texels.
    pub panorama_height: u32,
    /// Number of frame slices covering a full panorama refresh (`>= 1`).
    pub slices_per_cycle: u32,
    /// Active slice index in `0..slices_per_cycle`.
    pub current_slice: u32,
    /// Temporal reprojection blend factor in `[0.0, 1.0]` (`1.0` = instant overwrite).
    pub reprojection_blend: f32,
}

impl Default for PanoramaCacheSchedule {
    fn default() -> Self {
        Self {
            panorama_width: 512,
            panorama_height: 256,
            slices_per_cycle: 8,
            current_slice: 0,
            reprojection_blend: 0.25,
        }
    }
}

impl PanoramaCacheSchedule {
    /// Inclusive-start, exclusive-end row range `[row_start, row_end)` updated on the current frame.
    #[must_use]
    pub fn slice_row_range(&self) -> (u32, u32) {
        let slices = self.slices_per_cycle.max(1);
        let h = self.panorama_height.max(1);
        let slice = self.current_slice % slices;
        let rows_per_slice = h.div_ceil(slices);
        let start = (slice * rows_per_slice).min(h);
        let end = ((slice + 1) * rows_per_slice).min(h);
        (start, end)
    }

    /// Advance the panorama cache scheduler to the next frame slice.
    pub fn advance_frame(&mut self) {
        let slices = self.slices_per_cycle.max(1);
        self.current_slice = (self.current_slice + 1) % slices;
    }
}

/// Legacy atmosphere-state precipitation validation parameters.
///
/// The live shared renderer is [`crate::precipitation::PrecipitationPass`].
/// This older single-kind schema and its `vs_stateless_precip` WGSL remain
/// only for [`AtmosphereState`] serialization and the atmosphere pipeline
/// validation test; new scene code should not call them as a weather pass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecipitationParams {
    /// Particle kind (`None`, `Rain`, `Snow`, `Dust`).
    pub kind: PrecipitationKind,
    /// Normalized density / opacity in `[0.0, 1.0]`.
    pub density: f32,
    /// Active instanced particle count (`0..=MAX_STATELESS_PRECIP_PARTICLES`).
    pub particle_count: u32,
    /// Cubic wrapping cell extent around the camera in meters (`> 1.0`).
    pub cell_extent_m: f32,
    /// Terminal downward fall speed in m/s (`>= 0.0`).
    pub fall_speed_mps: f32,
    /// Wind advection drift velocity `[vx, vy, vz]` in m/s.
    pub wind_drift_mps: [f32; 3],
    /// Visual streak length in meters (elongated for rain, compact for snow/dust).
    pub streak_length_m: f32,
}

impl Default for PrecipitationParams {
    fn default() -> Self {
        Self {
            kind: PrecipitationKind::None,
            density: 0.0,
            particle_count: 0,
            cell_extent_m: 40.0,
            fall_speed_mps: 0.0,
            wind_drift_mps: [0.0, 0.0, 0.0],
            streak_length_m: 0.1,
        }
    }
}

impl PrecipitationParams {
    /// Linearly interpolate precipitation parameters between two states.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let density = lerp_f32(a.density, b.density, t).clamp(0.0, 1.0);
        let kind = if density <= 1e-4 {
            PrecipitationKind::None
        } else if a.kind == PrecipitationKind::None {
            b.kind
        } else if b.kind == PrecipitationKind::None || t < 0.5 {
            a.kind
        } else {
            b.kind
        };
        let count = lerp_f32(a.particle_count as f32, b.particle_count as f32, t)
            .round()
            .clamp(0.0, MAX_STATELESS_PRECIP_PARTICLES as f32) as u32;
        Self {
            kind,
            density,
            particle_count: count,
            cell_extent_m: lerp_f32(a.cell_extent_m, b.cell_extent_m, t).max(2.0),
            fall_speed_mps: lerp_f32(a.fall_speed_mps, b.fall_speed_mps, t).max(0.0),
            wind_drift_mps: lerp_vec3(a.wind_drift_mps, b.wind_drift_mps, t),
            streak_length_m: lerp_f32(a.streak_length_m, b.streak_length_m, t).max(0.02),
        }
    }

    /// 1:1 CPU mirror of the WGSL `vs_stateless_precip` `mod()` particle position evaluator.
    ///
    /// Guarantees every particle `0..particle_count` wraps seamlessly into
    /// `[camera_pos - cell_extent/2, camera_pos + cell_extent/2)` with zero CPU state arrays.
    #[must_use]
    pub fn evaluate_stateless_particle_pos(
        &self,
        particle_id: u32,
        camera_pos: [f32; 3],
        time_secs: f32,
    ) -> [f32; 3] {
        let box_size = self.cell_extent_m.max(1.0);
        let half_box = box_size * 0.5;
        let h = hash3_u32(particle_id);

        // Unwrapped world-space trajectory
        let raw_x = h[0] * box_size + self.wind_drift_mps[0] * time_secs;
        let raw_y = h[1] * box_size + (self.wind_drift_mps[1] - self.fall_speed_mps) * time_secs;
        let raw_z = h[2] * box_size + self.wind_drift_mps[2] * time_secs;

        // Euclidean mod() wrapping centered on camera_pos
        let wrapped_x =
            wrap_mod(raw_x - camera_pos[0] + half_box, box_size) - half_box + camera_pos[0];
        let wrapped_y =
            wrap_mod(raw_y - camera_pos[1] + half_box, box_size) - half_box + camera_pos[1];
        let wrapped_z =
            wrap_mod(raw_z - camera_pos[2] + half_box, box_size) - half_box + camera_pos[2];

        [wrapped_x, wrapped_y, wrapped_z]
    }
}

/// Interpolated PBR material response driven by atmospheric weather.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceWeatherPbrResponse {
    /// Global surface wetness in `[0.0, 1.0]`.
    pub wetness: f32,
    /// Roughness multiplier (`1.0` = dry, `0.18` = glossy rain-soaked).
    pub roughness_scale: f32,
    /// Porous-material albedo darkening factor in `[0.0, 1.0]` (`0.0` = none, `0.55` = soaked stone).
    pub porosity_darken: f32,
    /// Standing puddle fill level in `[0.0, 1.0]`.
    pub puddle_level: f32,
    /// Snow / frost accumulation bias in `[0.0, 1.0]`.
    pub snow_accumulation_bias: f32,
}

impl Default for SurfaceWeatherPbrResponse {
    fn default() -> Self {
        Self {
            wetness: 0.0,
            roughness_scale: 1.0,
            porosity_darken: 0.0,
            puddle_level: 0.0,
            snow_accumulation_bias: 0.0,
        }
    }
}

impl SurfaceWeatherPbrResponse {
    /// Linearly interpolate PBR surface weather response.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            wetness: lerp_f32(a.wetness, b.wetness, t).clamp(0.0, 1.0),
            roughness_scale: lerp_f32(a.roughness_scale, b.roughness_scale, t).clamp(0.05, 1.0),
            porosity_darken: lerp_f32(a.porosity_darken, b.porosity_darken, t).clamp(0.0, 1.0),
            puddle_level: lerp_f32(a.puddle_level, b.puddle_level, t).clamp(0.0, 1.0),
            snow_accumulation_bias: lerp_f32(a.snow_accumulation_bias, b.snow_accumulation_bias, t)
                .clamp(0.0, 1.0),
        }
    }
}

// ============================================================================
// 2. Unified AtmosphereState & GPU Uniform Block
// ============================================================================

/// Complete GPU-driven Atmosphere, Volumetric Cloud, Precipitation & Surface PBR state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtmosphereState {
    /// Unit vector pointing toward the sun in right-handed world space (`+Y` up).
    pub sun_direction: [f32; 3],
    /// Direct solar illuminance RGB (linear HDR).
    pub sun_illuminance: [f32; 3],
    /// Hillaire spherical-atmosphere physical scattering/absorption parameters.
    pub atmosphere: HillaireAtmosphereParams,
    /// Perlin-Worley volumetric cloud parameters.
    pub clouds: VolumetricCloudParams,
    /// Amortized sky/cloud panorama cache reprojection descriptor.
    pub panorama_cache: PanoramaCacheSchedule,
    /// Stateless vertex-shader `mod()` precipitation parameters.
    pub precipitation: PrecipitationParams,
    /// Interpolated PBR surface wetness, roughness, porosity, and puddle level.
    pub surface_pbr: SurfaceWeatherPbrResponse,
}

impl Default for AtmosphereState {
    fn default() -> Self {
        Self::from_preset(WeatherPreset::Clear)
    }
}

impl AtmosphereState {
    /// Construct a physically tuned [`AtmosphereState`] from a [`WeatherPreset`].
    #[must_use]
    pub fn from_preset(preset: WeatherPreset) -> Self {
        match preset {
            WeatherPreset::Clear => Self {
                sun_direction: normalize_vec3([0.38, 0.84, -0.39], [0.0, 1.0, 0.0]),
                sun_illuminance: [1.0, 0.97, 0.92],
                atmosphere: HillaireAtmosphereParams::default(),
                clouds: VolumetricCloudParams {
                    coverage: 0.12,
                    base_altitude_m: 1800.0,
                    top_altitude_m: 3600.0,
                    wind_velocity_mps: [6.0, 0.0, 2.0],
                    perlin_worley_erosion: 0.45,
                    density_scale: 0.04,
                    silver_lining_intensity: 0.55,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams::default(),
                surface_pbr: SurfaceWeatherPbrResponse::default(),
            },
            WeatherPreset::PartlyCloudy => Self {
                sun_direction: normalize_vec3([0.45, 0.72, -0.53], [0.0, 1.0, 0.0]),
                sun_illuminance: [0.96, 0.94, 0.90],
                atmosphere: HillaireAtmosphereParams {
                    mie_scattering_km: 5.2e-3,
                    ..HillaireAtmosphereParams::default()
                },
                clouds: VolumetricCloudParams {
                    coverage: 0.48,
                    base_altitude_m: 1500.0,
                    top_altitude_m: 4400.0,
                    wind_velocity_mps: [10.0, 0.0, 4.0],
                    perlin_worley_erosion: 0.40,
                    density_scale: 0.07,
                    silver_lining_intensity: 0.80,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams::default(),
                surface_pbr: SurfaceWeatherPbrResponse {
                    wetness: 0.08,
                    roughness_scale: 0.94,
                    porosity_darken: 0.05,
                    puddle_level: 0.0,
                    snow_accumulation_bias: 0.0,
                },
            },
            WeatherPreset::Overcast => Self {
                sun_direction: normalize_vec3([0.30, 0.65, -0.70], [0.0, 1.0, 0.0]),
                sun_illuminance: [0.58, 0.60, 0.64],
                atmosphere: HillaireAtmosphereParams {
                    mie_scattering_km: 9.5e-3,
                    mie_absorption_km: 6.0e-3,
                    mie_anisotropy_g: 0.72,
                    ..HillaireAtmosphereParams::default()
                },
                clouds: VolumetricCloudParams {
                    coverage: 0.86,
                    base_altitude_m: 1100.0,
                    top_altitude_m: 4800.0,
                    wind_velocity_mps: [12.0, 0.0, 5.0],
                    perlin_worley_erosion: 0.28,
                    density_scale: 0.11,
                    silver_lining_intensity: 0.35,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams::default(),
                surface_pbr: SurfaceWeatherPbrResponse {
                    wetness: 0.25,
                    roughness_scale: 0.80,
                    porosity_darken: 0.16,
                    puddle_level: 0.05,
                    snow_accumulation_bias: 0.0,
                },
            },
            WeatherPreset::RainStorm => Self {
                sun_direction: normalize_vec3([0.25, 0.50, -0.83], [0.0, 1.0, 0.0]),
                sun_illuminance: [0.34, 0.38, 0.45],
                atmosphere: HillaireAtmosphereParams {
                    mie_scattering_km: 14.0e-3,
                    mie_absorption_km: 9.0e-3,
                    mie_anisotropy_g: 0.76,
                    ..HillaireAtmosphereParams::default()
                },
                clouds: VolumetricCloudParams {
                    coverage: 0.96,
                    base_altitude_m: 850.0,
                    top_altitude_m: 5800.0,
                    wind_velocity_mps: [20.0, 0.0, 8.5],
                    perlin_worley_erosion: 0.22,
                    density_scale: 0.15,
                    silver_lining_intensity: 0.20,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams {
                    kind: PrecipitationKind::Rain,
                    density: 0.92,
                    particle_count: MAX_STATELESS_PRECIP_PARTICLES,
                    cell_extent_m: 36.0,
                    fall_speed_mps: 16.5,
                    wind_drift_mps: [5.5, 0.0, 2.2],
                    streak_length_m: 0.55,
                },
                surface_pbr: SurfaceWeatherPbrResponse {
                    wetness: 0.95,
                    roughness_scale: 0.22,
                    porosity_darken: 0.52,
                    puddle_level: 0.85,
                    snow_accumulation_bias: 0.0,
                },
            },
            WeatherPreset::SnowSquall => Self {
                sun_direction: normalize_vec3([0.22, 0.42, -0.88], [0.0, 1.0, 0.0]),
                sun_illuminance: [0.68, 0.74, 0.84],
                atmosphere: HillaireAtmosphereParams {
                    mie_scattering_km: 12.5e-3,
                    mie_absorption_km: 4.0e-3,
                    mie_anisotropy_g: 0.68,
                    ..HillaireAtmosphereParams::default()
                },
                clouds: VolumetricCloudParams {
                    coverage: 0.90,
                    base_altitude_m: 900.0,
                    top_altitude_m: 4500.0,
                    wind_velocity_mps: [16.0, 0.0, -7.0],
                    perlin_worley_erosion: 0.30,
                    density_scale: 0.12,
                    silver_lining_intensity: 0.40,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams {
                    kind: PrecipitationKind::Snow,
                    density: 0.85,
                    particle_count: 80_000,
                    cell_extent_m: 32.0,
                    fall_speed_mps: 2.2,
                    wind_drift_mps: [6.8, 0.0, -3.1],
                    streak_length_m: 0.08,
                },
                surface_pbr: SurfaceWeatherPbrResponse {
                    wetness: 0.18,
                    roughness_scale: 0.72,
                    porosity_darken: 0.08,
                    puddle_level: 0.0,
                    snow_accumulation_bias: 0.92,
                },
            },
            WeatherPreset::GoldenHour => Self {
                sun_direction: normalize_vec3([0.96, 0.11, -0.25], [0.0, 1.0, 0.0]),
                sun_illuminance: [1.0, 0.68, 0.38],
                atmosphere: HillaireAtmosphereParams {
                    mie_scattering_km: 7.5e-3,
                    mie_absorption_km: 5.5e-3,
                    mie_anisotropy_g: 0.86,
                    ..HillaireAtmosphereParams::default()
                },
                clouds: VolumetricCloudParams {
                    coverage: 0.36,
                    base_altitude_m: 1700.0,
                    top_altitude_m: 4000.0,
                    wind_velocity_mps: [7.5, 0.0, 2.5],
                    perlin_worley_erosion: 0.48,
                    density_scale: 0.055,
                    silver_lining_intensity: 1.15,
                },
                panorama_cache: PanoramaCacheSchedule::default(),
                precipitation: PrecipitationParams::default(),
                surface_pbr: SurfaceWeatherPbrResponse {
                    wetness: 0.04,
                    roughness_scale: 0.98,
                    porosity_darken: 0.02,
                    puddle_level: 0.0,
                    snow_accumulation_bias: 0.0,
                },
            },
        }
    }

    /// Smoothly interpolate two [`AtmosphereState`] values at blend factor `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        if t <= 0.0 {
            return *a;
        }
        if t >= 1.0 {
            return *b;
        }
        let sun_dir = normalize_vec3(
            lerp_vec3(a.sun_direction, b.sun_direction, t),
            a.sun_direction,
        );
        Self {
            sun_direction: sun_dir,
            sun_illuminance: lerp_vec3(a.sun_illuminance, b.sun_illuminance, t),
            atmosphere: HillaireAtmosphereParams::lerp(&a.atmosphere, &b.atmosphere, t),
            clouds: VolumetricCloudParams::lerp(&a.clouds, &b.clouds, t),
            panorama_cache: PanoramaCacheSchedule {
                panorama_width: if t < 0.5 {
                    a.panorama_cache.panorama_width
                } else {
                    b.panorama_cache.panorama_width
                },
                panorama_height: if t < 0.5 {
                    a.panorama_cache.panorama_height
                } else {
                    b.panorama_cache.panorama_height
                },
                slices_per_cycle: if t < 0.5 {
                    a.panorama_cache.slices_per_cycle
                } else {
                    b.panorama_cache.slices_per_cycle
                },
                current_slice: if t < 0.5 {
                    a.panorama_cache.current_slice
                } else {
                    b.panorama_cache.current_slice
                },
                reprojection_blend: lerp_f32(
                    a.panorama_cache.reprojection_blend,
                    b.panorama_cache.reprojection_blend,
                    t,
                )
                .clamp(0.0, 1.0),
            },
            precipitation: PrecipitationParams::lerp(&a.precipitation, &b.precipitation, t),
            surface_pbr: SurfaceWeatherPbrResponse::lerp(&a.surface_pbr, &b.surface_pbr, t),
        }
    }

    /// Convert this atmosphere state into a [`WeatherCondition`] for coupling with
    /// [`crate::weather_surface::DeformableSurfaceField`].
    #[must_use]
    pub fn to_weather_condition(&self) -> WeatherCondition {
        let wind = Vec3::from_array(self.precipitation.wind_drift_mps);
        let speed = wind.length();
        match self.precipitation.kind {
            PrecipitationKind::None | PrecipitationKind::Dust => WeatherCondition::Clear,
            PrecipitationKind::Rain => {
                if speed > 4.0 {
                    WeatherCondition::Storm {
                        intensity: self.precipitation.density,
                        wind,
                    }
                } else {
                    WeatherCondition::Rain {
                        intensity: self.precipitation.density,
                    }
                }
            }
            PrecipitationKind::Snow => {
                if speed > 4.0 {
                    WeatherCondition::Blizzard {
                        intensity: self.precipitation.density,
                        wind,
                    }
                } else {
                    WeatherCondition::Snow {
                        intensity: self.precipitation.density,
                    }
                }
            }
        }
    }

    /// Pack into 16-byte-aligned [`GpuAtmosphereUniforms`] matching [`ATMOSPHERE_WEATHER_WGSL`].
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        time_secs: f32,
    ) -> GpuAtmosphereUniforms {
        let (row_start, row_end) = self.panorama_cache.slice_row_range();
        GpuAtmosphereUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            sun_dir_time: [
                self.sun_direction[0],
                self.sun_direction[1],
                self.sun_direction[2],
                time_secs,
            ],
            sun_illuminance_g: [
                self.sun_illuminance[0],
                self.sun_illuminance[1],
                self.sun_illuminance[2],
                self.atmosphere.mie_anisotropy_g,
            ],
            camera_pos_cell: [
                camera_pos[0],
                camera_pos[1],
                camera_pos[2],
                self.precipitation.cell_extent_m,
            ],
            rayleigh_scale: [
                self.atmosphere.rayleigh_scattering_km[0],
                self.atmosphere.rayleigh_scattering_km[1],
                self.atmosphere.rayleigh_scattering_km[2],
                self.atmosphere.rayleigh_scale_height_km,
            ],
            mie_planet_params: [
                self.atmosphere.mie_scattering_km,
                self.atmosphere.mie_absorption_km,
                self.atmosphere.mie_scale_height_km,
                self.atmosphere.planet_radius_km,
            ],
            ozone_atmo_top: [
                self.atmosphere.ozone_absorption_km[0],
                self.atmosphere.ozone_absorption_km[1],
                self.atmosphere.ozone_absorption_km[2],
                self.atmosphere.atmosphere_radius_km,
            ],
            cloud_params: [
                self.clouds.coverage,
                self.clouds.base_altitude_m,
                self.clouds.top_altitude_m,
                self.clouds.density_scale,
            ],
            cloud_wind_erosion: [
                self.clouds.wind_velocity_mps[0],
                self.clouds.wind_velocity_mps[1],
                self.clouds.wind_velocity_mps[2],
                self.clouds.perlin_worley_erosion,
            ],
            precip_wind_fall: [
                self.precipitation.wind_drift_mps[0],
                self.precipitation.wind_drift_mps[1],
                self.precipitation.wind_drift_mps[2],
                self.precipitation.fall_speed_mps,
            ],
            precip_misc: [
                self.precipitation.density,
                self.precipitation.streak_length_m,
                self.clouds.silver_lining_intensity,
                self.surface_pbr.wetness,
            ],
            panorama_slice: [
                self.panorama_cache.panorama_width.max(1),
                self.panorama_cache.panorama_height.max(1),
                row_start,
                row_end,
            ],
            precip_counts: [
                self.precipitation.kind.as_u32(),
                self.precipitation.particle_count,
                self.panorama_cache.current_slice,
                self.panorama_cache.slices_per_cycle.max(1),
            ],
        }
    }
}

/// GPU-ready 16-byte-aligned uniform block (`256` bytes) for [`ATMOSPHERE_WEATHER_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuAtmosphereUniforms {
    /// Camera view-projection matrix for `vs_stateless_precip`.
    pub view_proj: [[f32; 4]; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, time_secs]`
    pub sun_dir_time: [f32; 4],
    /// `[sun_r, sun_g, sun_b, mie_anisotropy_g]`
    pub sun_illuminance_g: [f32; 4],
    /// `[cam_x, cam_y, cam_z, precip_cell_extent_m]`
    pub camera_pos_cell: [f32; 4],
    /// `[rayleigh_r, rayleigh_g, rayleigh_b, rayleigh_scale_height_km]`
    pub rayleigh_scale: [f32; 4],
    /// `[mie_scatter, mie_absorb, mie_scale_height_km, planet_radius_km]`
    pub mie_planet_params: [f32; 4],
    /// `[ozone_r, ozone_g, ozone_b, atmosphere_radius_km]`
    pub ozone_atmo_top: [f32; 4],
    /// `[cloud_coverage, cloud_base_m, cloud_top_m, cloud_density_scale]`
    pub cloud_params: [f32; 4],
    /// `[cloud_wind_x, cloud_wind_y, cloud_wind_z, perlin_worley_erosion]`
    pub cloud_wind_erosion: [f32; 4],
    /// `[precip_wind_x, precip_wind_y, precip_wind_z, precip_fall_speed_mps]`
    pub precip_wind_fall: [f32; 4],
    /// `[precip_density, streak_length_m, silver_lining_intensity, surface_wetness]`
    pub precip_misc: [f32; 4],
    /// `[panorama_width, panorama_height, slice_row_start, slice_row_end]`
    pub panorama_slice: [u32; 4],
    /// `[precip_kind, particle_count, current_slice, slices_per_cycle]`
    pub precip_counts: [u32; 4],
}

// ============================================================================
// 3. Unified WGSL Module (Hillaire Sky + Perlin-Worley Clouds + Stateless Precip)
// ============================================================================

/// Unified WGSL shader module for Convergence Phase 3 Atmosphere & Weather:
/// - `cs_atmosphere_panorama`: `@compute` Hillaire sky transmittance + Perlin-Worley volumetric
///   cloud raymarcher writing amortized panorama slices.
/// - Legacy validation-only `vs_stateless_precip` / `fs_stateless_precip`: the old stateless
///   ribbon precipitation. The live renderer is [`crate::precipitation::PrecipitationPass`].
pub const ATMOSPHERE_WEATHER_WGSL: &str = r#"
struct AtmosphereUniforms {
    view_proj: mat4x4<f32>,
    sun_dir_time: vec4<f32>,
    sun_illuminance_g: vec4<f32>,
    camera_pos_cell: vec4<f32>,
    rayleigh_scale: vec4<f32>,
    mie_planet_params: vec4<f32>,
    ozone_atmo_top: vec4<f32>,
    cloud_params: vec4<f32>,
    cloud_wind_erosion: vec4<f32>,
    precip_wind_fall: vec4<f32>,
    precip_misc: vec4<f32>,
    panorama_slice: vec4<u32>,
    precip_counts: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> u_atmo: AtmosphereUniforms;

@group(0) @binding(1)
var<storage, read_write> out_panorama: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn wrap_mod(x: f32, m: f32) -> f32 {
    return x - m * floor(x / m);
}

fn hash3_u32(id: u32) -> vec3<f32> {
    var h1: u32 = id * 747796405u + 2891336453u;
    h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
    h1 = h1 ^ (h1 >> 22u);

    var h2: u32 = (id + 0x9E3779B9u) * 747796405u + 2891336453u;
    h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
    h2 = h2 ^ (h2 >> 22u);

    var h3: u32 = (id + 0x517CC1B7u) * 747796405u + 2891336453u;
    h3 = ((h3 >> ((h3 >> 28u) + 4u)) ^ h3) * 277803737u;
    h3 = h3 ^ (h3 >> 22u);

    let inv24: f32 = 1.0 / 16777216.0;
    return vec3<f32>(
        f32(h1 >> 8u) * inv24,
        f32(h2 >> 8u) * inv24,
        f32(h3 >> 8u) * inv24
    );
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yxz + vec3<f32>(33.33));
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash33(i + vec3<f32>(0.0, 0.0, 0.0)).x;
    let n100 = hash33(i + vec3<f32>(1.0, 0.0, 0.0)).x;
    let n010 = hash33(i + vec3<f32>(0.0, 1.0, 0.0)).x;
    let n110 = hash33(i + vec3<f32>(1.0, 1.0, 0.0)).x;
    let n001 = hash33(i + vec3<f32>(0.0, 0.0, 1.0)).x;
    let n101 = hash33(i + vec3<f32>(1.0, 0.0, 1.0)).x;
    let n011 = hash33(i + vec3<f32>(0.0, 1.0, 1.0)).x;
    let n111 = hash33(i + vec3<f32>(1.0, 1.0, 1.0)).x;

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn worley_3d(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let frac_p = fract(p);
    var min_d2: f32 = 2.0;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let offset = vec3<f32>(f32(dx), f32(dy), f32(dz));
                let jitter = hash33(cell + offset);
                let diff = offset + jitter - frac_p;
                min_d2 = min(min_d2, dot(diff, diff));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d2), 0.0, 1.0);
}

fn eval_perlin_worley_cloud(pos_m: vec3<f32>) -> f32 {
    let time = u_atmo.sun_dir_time.w;
    let wind = u_atmo.cloud_wind_erosion.xyz;
    let erosion = u_atmo.cloud_wind_erosion.w;
    let coverage = u_atmo.cloud_params.x;
    let base_h = u_atmo.cloud_params.y;
    let top_h = u_atmo.cloud_params.z;

    let h_frac = clamp((pos_m.y - base_h) / max(top_h - base_h, 1.0), 0.0, 1.0);
    let height_grad = smoothstep(0.0, 0.2, h_frac) * (1.0 - smoothstep(0.7, 1.0, h_frac));

    let p = (pos_m + wind * time) * 0.00035;
    let perlin = 0.65 * value_noise_3d(p) + 0.35 * value_noise_3d(p * 2.13);
    let worley = worley_3d(p * 2.4);
    let base_shape = mix(perlin, worley, 0.35) * height_grad;
    let eroded = clamp((base_shape - (1.0 - coverage) * 0.72) / max(coverage, 0.08), 0.0, 1.0);
    let detail = worley_3d(p * 6.0);
    return max(eroded - detail * erosion * 0.35, 0.0);
}

fn hillaire_transmittance(altitude_km: f32, cos_zenith: f32) -> vec3<f32> {
    let r_planet = u_atmo.mie_planet_params.w;
    let r_top = u_atmo.ozone_atmo_top.w;
    let r0 = r_planet + max(altitude_km, 0.0);
    let mu = clamp(cos_zenith, -1.0, 1.0);
    let disc = max(r0 * r0 * (mu * mu - 1.0) + r_top * r_top, 0.0);
    let dist = max(-r0 * mu + sqrt(disc), 0.0);
    let steps: u32 = 16u;
    let ds = dist / f32(steps);

    let h_r = max(u_atmo.rayleigh_scale.w, 0.1);
    let h_m = max(u_atmo.mie_planet_params.z, 0.1);

    var od_r: f32 = 0.0;
    var od_m: f32 = 0.0;
    var od_o: f32 = 0.0;
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let s = (f32(i) + 0.5) * ds;
        let r_s = sqrt(max(r0 * r0 + s * s + 2.0 * r0 * s * mu, 0.0));
        let h = max(r_s - r_planet, 0.0);
        od_r = od_r + exp(-h / h_r) * ds;
        od_m = od_m + exp(-h / h_m) * ds;
        od_o = od_o + max(1.0 - abs(h - 25.0) / 15.0, 0.0) * ds;
    }

    let mie_ext = max(u_atmo.mie_planet_params.x + u_atmo.mie_planet_params.y, 0.0);
    let tau = u_atmo.rayleigh_scale.xyz * od_r
        + vec3<f32>(mie_ext * od_m)
        + u_atmo.ozone_atmo_top.xyz * od_o;
    return exp(-max(tau, vec3<f32>(0.0)));
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
    return (1.0 - g2) / (4.0 * PI * denom);
}

@compute @workgroup_size(8, 8, 1)
fn cs_atmosphere_panorama(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u_atmo.panorama_slice.x;
    let height = u_atmo.panorama_slice.y;
    let row_start = u_atmo.panorama_slice.z;
    let row_end = u_atmo.panorama_slice.w;

    let px = gid.x;
    let py = row_start + gid.y;
    if (px >= width || py >= row_end || py >= height) {
        return;
    }

    let u = (f32(px) + 0.5) / f32(max(width, 1u));
    let v = (f32(py) + 0.5) / f32(max(height, 1u));
    let azimuth = u * TAU;
    let elevation = (0.5 - v) * PI; // top row = +PI/2 (zenith), bottom row = -PI/2 (nadir)
    let cos_e = cos(elevation);
    let view_dir = normalize(vec3<f32>(cos_e * sin(azimuth), sin(elevation), -cos_e * cos(azimuth)));

    let sun_dir = normalize(u_atmo.sun_dir_time.xyz);
    let sun_illum = u_atmo.sun_illuminance_g.xyz;
    let mie_g = u_atmo.sun_illuminance_g.w;

    let view_mu = max(view_dir.y, 0.015);
    let sun_mu = max(sun_dir.y, -0.05);
    let t_view = hillaire_transmittance(0.05, view_mu);
    let t_sun = hillaire_transmittance(0.05, sun_mu);

    let cos_theta = dot(view_dir, sun_dir);
    let phase_r = (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
    let phase_m = hg_phase(cos_theta, mie_g);

    let scatter_r = u_atmo.rayleigh_scale.xyz * phase_r * 24.0;
    let scatter_m = vec3<f32>(u_atmo.mie_planet_params.x * phase_m * 16.0);
    var sky_radiance = sun_illum * t_sun * (scatter_r + scatter_m) * (vec3<f32>(1.0) - t_view * 0.55);
    sky_radiance = max(sky_radiance, vec3<f32>(0.01, 0.015, 0.025));

    // Perlin-Worley volumetric cloud raymarch across upper hemisphere
    var cloud_transmittance: f32 = 1.0;
    let coverage = u_atmo.cloud_params.x;
    if (view_dir.y > 0.02 && coverage > 0.005) {
        let base_h = u_atmo.cloud_params.y;
        let top_h = u_atmo.cloud_params.z;
        let density_scale = u_atmo.cloud_params.w;
        let silver = u_atmo.precip_misc.z;

        let t_enter = base_h / view_dir.y;
        let t_exit = min(top_h / view_dir.y, 45000.0);
        let march_steps: u32 = 8u;
        let dt = max(t_exit - t_enter, 0.0) / f32(march_steps);
        var cloud_scatter = vec3<f32>(0.0);
        let cloud_phase = mix(0.25, hg_phase(cos_theta, 0.65) * (1.0 + silver), 0.55);

        for (var s: u32 = 0u; s < march_steps; s = s + 1u) {
            let dist = t_enter + (f32(s) + 0.5) * dt;
            let sample_pos = u_atmo.camera_pos_cell.xyz + view_dir * dist;
            let d = eval_perlin_worley_cloud(sample_pos) * density_scale;
            if (d > 1e-4) {
                let step_t = exp(-d * dt * 0.015);
                let local_lit = sun_illum * t_sun * (0.35 + cloud_phase * 1.4);
                cloud_scatter = cloud_scatter + cloud_transmittance * (1.0 - step_t) * local_lit;
                cloud_transmittance = cloud_transmittance * step_t;
            }
        }
        sky_radiance = sky_radiance * cloud_transmittance + cloud_scatter;
    }

    let out_idx = py * width + px;
    out_panorama[out_idx] = vec4<f32>(sky_radiance, cloud_transmittance);
}

struct PrecipVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_stateless_precip(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> PrecipVertexOut {
    var out: PrecipVertexOut;
    let kind = u_atmo.precip_counts.x;
    let count = u_atmo.precip_counts.y;
    let density = u_atmo.precip_misc.x;
    if (kind == 0u || iid >= count || density <= 0.001) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0, 0.0);
        out.alpha = 0.0;
        return out;
    }

    let cam = u_atmo.camera_pos_cell.xyz;
    let box_size = max(u_atmo.camera_pos_cell.w, 1.0);
    let half_box = box_size * 0.5;
    let time = u_atmo.sun_dir_time.w;
    let wind = u_atmo.precip_wind_fall.xyz;
    let fall = u_atmo.precip_wind_fall.w;
    let streak_len = u_atmo.precip_misc.y;

    let h = hash3_u32(iid);
    let raw_pos = h * box_size + vec3<f32>(wind.x, wind.y - fall, wind.z) * time;
    let wrapped = vec3<f32>(
        wrap_mod(raw_pos.x - cam.x + half_box, box_size) - half_box + cam.x,
        wrap_mod(raw_pos.y - cam.y + half_box, box_size) - half_box + cam.y,
        wrap_mod(raw_pos.z - cam.z + half_box, box_size) - half_box + cam.z
    );

    // 2-triangle ribbon quad expanded along particle velocity
    var quad_corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, 0.0),
        vec2<f32>( 1.0, 0.0),
        vec2<f32>( 1.0, 1.0),
        vec2<f32>(-1.0, 0.0),
        vec2<f32>( 1.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let c = quad_corners[vid % 6u];
    let vel = vec3<f32>(wind.x, wind.y - max(fall, 0.1), wind.z);
    let vel_dir = normalize(vel);
    let to_cam = normalize(cam - wrapped + vec3<f32>(0.0, 0.0, 1e-4));
    let side = normalize(cross(vel_dir, to_cam) + vec3<f32>(1e-4, 0.0, 0.0));
    let width_m = select(0.035, 0.012, kind == 1u);

    let world_pos = wrapped + side * (c.x * width_m) - vel_dir * (c.y * streak_len);
    out.clip_pos = u_atmo.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = vec2<f32>(c.x * 0.5 + 0.5, c.y);
    out.alpha = density;
    return out;
}

@fragment
fn fs_stateless_precip(in: PrecipVertexOut) -> @location(0) vec4<f32> {
    let radial = 1.0 - abs(in.uv.x * 2.0 - 1.0);
    let tip = sin(in.uv.y * PI);
    let kind = u_atmo.precip_counts.x;
    let tint = select(vec3<f32>(0.92, 0.95, 1.0), vec3<f32>(0.76, 0.84, 0.95), kind == 1u);
    let alpha = clamp(radial * tip * in.alpha * 0.75, 0.0, 1.0);
    return vec4<f32>(tint * u_atmo.sun_illuminance_g.xyz, alpha);
}
"#;

// ============================================================================
// 4. Live Metal / wgpu 30 Shader & Pipeline Validation
// ============================================================================

/// Receipt returned by [`validate_atmosphere_pipelines_on_device`] after compiling and executing
/// `ATMOSPHERE_WEATHER_WGSL` on a live `wgpu 30` hardware device.
#[derive(Clone, Debug, PartialEq)]
pub struct AtmosphereGpuValidationReceipt {
    /// Underlying GPU adapter/backend summary.
    pub adapter_summary: String,
    /// `true` when executed on a real hardware `wgpu::Device` (e.g. Apple Silicon Metal).
    pub hardware_executed: bool,
    /// Number of panorama texels written by `cs_atmosphere_panorama`.
    pub panorama_texels_written: u32,
    /// Mean RGB luminance sampled at the zenith row of the GPU panorama output.
    pub zenith_luminance: f32,
    /// Mean RGB luminance sampled near the horizon row of the GPU panorama output.
    pub horizon_luminance: f32,
    /// `true` when `vs_stateless_precip` + `fs_stateless_precip` render pipeline validated cleanly.
    pub precip_pipeline_validated: bool,
}

/// Compile [`ATMOSPHERE_WEATHER_WGSL`], dispatch `cs_atmosphere_panorama` on a live
/// [`WgpuRenderDevice`], read back and verify the GPU panorama output, and validate the
/// `vs_stateless_precip` + `fs_stateless_precip` render pipeline for 100k-particle draws.
pub fn validate_atmosphere_pipelines_on_device(
    render_device: &WgpuRenderDevice,
    state: &AtmosphereState,
) -> Result<AtmosphereGpuValidationReceipt, RenderHardwareError> {
    let adapter_summary = render_device.adapter_summary();
    let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
        return Ok(AtmosphereGpuValidationReceipt {
            adapter_summary,
            hardware_executed: false,
            panorama_texels_written: 0,
            zenith_luminance: 0.0,
            horizon_luminance: 0.0,
            precip_pipeline_validated: false,
        });
    };

    // Configure a compact 64x32 single-slice panorama for deterministic GPU readback validation
    let mut test_state = *state;
    test_state.panorama_cache = PanoramaCacheSchedule {
        panorama_width: 64,
        panorama_height: 32,
        slices_per_cycle: 1,
        current_slice: 0,
        reprojection_blend: 1.0,
    };

    let uniforms = test_state.to_gpu_uniforms(Mat4::IDENTITY, [0.0, 2.0, 0.0], 1.5);
    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("atmosphere_uniforms_buf"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let texel_count =
        test_state.panorama_cache.panorama_width * test_state.panorama_cache.panorama_height;
    let byte_size = u64::from(texel_count) * (std::mem::size_of::<[f32; 4]>() as u64);

    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("atmosphere_panorama_out_buf"),
        size: byte_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("atmosphere_panorama_staging_buf"),
        size: byte_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("atmosphere_weather_wgsl"),
        source: wgpu::ShaderSource::Wgsl(ATMOSPHERE_WEATHER_WGSL.into()),
    });

    // 1. Compute pipeline: cs_atmosphere_panorama
    let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("atmosphere_compute_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("atmosphere_compute_pl"),
        bind_group_layouts: &[Some(&compute_bgl)],
        immediate_size: 0,
    });

    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_atmosphere_panorama_pipeline"),
        layout: Some(&compute_pl),
        module: &shader_module,
        entry_point: Some("cs_atmosphere_panorama"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("atmosphere_compute_bg"),
        layout: &compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buf.as_entire_binding(),
            },
        ],
    });

    // 2. Render pipeline: vs_stateless_precip + fs_stateless_precip (100k instanced particles)
    let precip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("stateless_precip_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let precip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("stateless_precip_pl"),
        bind_group_layouts: &[Some(&precip_bgl)],
        immediate_size: 0,
    });

    let _precip_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("stateless_precip_pipeline"),
        layout: Some(&precip_pl),
        vertex: wgpu::VertexState {
            module: &shader_module,
            entry_point: Some("vs_stateless_precip"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader_module,
            entry_point: Some("fs_stateless_precip"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // 3. Dispatch compute pass & read back panorama buffer
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("atmosphere_validation_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_atmosphere_panorama_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&compute_pipeline);
        cpass.set_bind_group(0, &compute_bg, &[]);
        let wg_x = test_state.panorama_cache.panorama_width.div_ceil(8);
        let wg_y = test_state.panorama_cache.panorama_height.div_ceil(8);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, byte_size);
    queue.submit(Some(encoder.finish()));

    let slice = staging_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| RenderHardwareError::Execution(format!("map channel closed: {e}")))?
        .map_err(RenderHardwareError::BufferMap)?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("get_mapped_range failed: {e}")))?;
    let texels: &[[f32; 4]] = bytemuck::cast_slice(&mapped);

    let w = test_state.panorama_cache.panorama_width as usize;
    let h = test_state.panorama_cache.panorama_height as usize;

    for (i, px) in texels.iter().enumerate() {
        if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
            return Err(RenderHardwareError::Execution(format!(
                "non-finite GPU panorama texel at index {i}: {px:?}"
            )));
        }
    }

    let luma = |px: [f32; 4]| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
    let zenith_row = &texels[0..w];
    let horizon_row_idx = (h / 2).saturating_sub(1);
    let horizon_row = &texels[horizon_row_idx * w..(horizon_row_idx + 1) * w];

    let zenith_luminance = zenith_row.iter().map(|&p| luma(p)).sum::<f32>() / (w.max(1) as f32);
    let horizon_luminance = horizon_row.iter().map(|&p| luma(p)).sum::<f32>() / (w.max(1) as f32);

    drop(mapped);
    staging_buf.unmap();

    Ok(AtmosphereGpuValidationReceipt {
        adapter_summary,
        hardware_executed: true,
        panorama_texels_written: texel_count,
        zenith_luminance,
        horizon_luminance,
        precip_pipeline_validated: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_preset_interpolation_invariants() {
        let presets = [
            WeatherPreset::Clear,
            WeatherPreset::PartlyCloudy,
            WeatherPreset::Overcast,
            WeatherPreset::RainStorm,
            WeatherPreset::SnowSquall,
            WeatherPreset::GoldenHour,
        ];
        for preset in presets {
            let s = AtmosphereState::from_preset(preset);
            let sun_len = (s.sun_direction[0] * s.sun_direction[0]
                + s.sun_direction[1] * s.sun_direction[1]
                + s.sun_direction[2] * s.sun_direction[2])
                .sqrt();
            assert!(
                (sun_len - 1.0).abs() < 1e-4,
                "sun_direction must be unit length for {preset:?}"
            );
            assert!((0.0..=1.0).contains(&s.clouds.coverage));
            assert!((0.0..=1.0).contains(&s.surface_pbr.wetness));
            assert!((0.0..=1.0).contains(&s.surface_pbr.puddle_level));
            assert!((0.05..=1.0).contains(&s.surface_pbr.roughness_scale));
        }

        let clear = AtmosphereState::from_preset(WeatherPreset::Clear);
        let storm = AtmosphereState::from_preset(WeatherPreset::RainStorm);

        // Endpoint identities
        assert_eq!(AtmosphereState::lerp(&clear, &storm, 0.0), clear);
        assert_eq!(AtmosphereState::lerp(&clear, &storm, 1.0), storm);

        // Midpoint monotonic interpolation
        let mid = AtmosphereState::lerp(&clear, &storm, 0.5);
        assert!(
            mid.clouds.coverage > clear.clouds.coverage
                && mid.clouds.coverage < storm.clouds.coverage
        );
        assert!(
            mid.surface_pbr.wetness > clear.surface_pbr.wetness
                && mid.surface_pbr.wetness < storm.surface_pbr.wetness
        );
        assert!(
            mid.surface_pbr.roughness_scale < clear.surface_pbr.roughness_scale
                && mid.surface_pbr.roughness_scale > storm.surface_pbr.roughness_scale
        );
        assert!(
            mid.surface_pbr.puddle_level > clear.surface_pbr.puddle_level
                && mid.surface_pbr.puddle_level < storm.surface_pbr.puddle_level
        );
        assert_eq!(mid.precipitation.kind, PrecipitationKind::Rain);
        assert_eq!(
            mid.precipitation.particle_count,
            MAX_STATELESS_PRECIP_PARTICLES / 2
        );

        // WeatherCondition bridge
        assert!(matches!(
            clear.to_weather_condition(),
            WeatherCondition::Clear
        ));
        assert!(matches!(
            storm.to_weather_condition(),
            WeatherCondition::Storm { .. }
        ));
        let snow = AtmosphereState::from_preset(WeatherPreset::SnowSquall);
        assert!(matches!(
            snow.to_weather_condition(),
            WeatherCondition::Blizzard { .. }
        ));
    }

    #[test]
    fn hillaire_transmittance_bounds_zenith_vs_horizon() {
        let hillaire = HillaireAtmosphereParams::default();

        let t_zenith = hillaire.transmittance_to_space(0.0, 1.0);
        let t_mid = hillaire.transmittance_to_space(0.0, 0.35);
        let t_horizon = hillaire.transmittance_to_space(0.0, 0.02);

        for c in 0..3 {
            assert!(t_zenith[c] > 0.0 && t_zenith[c] <= 1.0);
            assert!(t_mid[c] > 0.0 && t_mid[c] <= 1.0);
            assert!(t_horizon[c] > 0.0 && t_horizon[c] <= 1.0);
            assert!(
                t_zenith[c] > t_mid[c] && t_mid[c] > t_horizon[c],
                "transmittance must decrease monotonically from zenith to horizon (channel {c}: zenith={}, mid={}, horizon={})",
                t_zenith[c],
                t_mid[c],
                t_horizon[c]
            );
        }

        // Rayleigh λ^-4 scattering attenuates blue far more than red at the horizon (warm sunsets)
        assert!(
            t_horizon[0] > t_horizon[1] && t_horizon[1] > t_horizon[2],
            "horizon transmittance must preserve Rayleigh red > green > blue, got {t_horizon:?}"
        );

        // Panorama cache slice schedule covers all rows without gaps
        let mut sched = PanoramaCacheSchedule {
            panorama_width: 512,
            panorama_height: 256,
            slices_per_cycle: 8,
            current_slice: 0,
            reprojection_blend: 0.25,
        };
        let mut covered_rows = 0u32;
        for _ in 0..8 {
            let (start, end) = sched.slice_row_range();
            assert!(end > start);
            covered_rows += end - start;
            sched.advance_frame();
        }
        assert_eq!(covered_rows, 256);
        assert_eq!(sched.current_slice, 0);
    }

    #[test]
    fn stateless_mod_precipitation_wrapping_periodicity() {
        let storm = AtmosphereState::from_preset(WeatherPreset::RainStorm);
        let precip = storm.precipitation;
        assert_eq!(precip.particle_count, MAX_STATELESS_PRECIP_PARTICLES);

        let box_size = precip.cell_extent_m;
        let half_box = box_size * 0.5;
        let cam_a = [12.5, 4.0, -28.0];
        let cam_b = [
            cam_a[0] + box_size * 3.0,
            cam_a[1] - box_size * 2.0,
            cam_a[2] + box_size,
        ];

        // Sample across the 100k particle ID space
        for id in (0..MAX_STATELESS_PRECIP_PARTICLES).step_by(997) {
            let p_a = precip.evaluate_stateless_particle_pos(id, cam_a, 7.25);
            let p_b = precip.evaluate_stateless_particle_pos(id, cam_b, 7.25);

            for axis in 0..3 {
                let rel_a = p_a[axis] - cam_a[axis];
                let rel_b = p_b[axis] - cam_b[axis];
                assert!(
                    rel_a >= -half_box - 1e-4 && rel_a < half_box + 1e-4,
                    "particle {id} axis {axis} escaped wrapping box: rel={rel_a}, half_box={half_box}"
                );
                assert!(
                    (rel_a - rel_b).abs() < 1e-3,
                    "stateless mod() wrapping must be periodic under integer cell_extent shifts (id={id}, axis={axis}: rel_a={rel_a}, rel_b={rel_b})"
                );
            }
        }
    }

    #[test]
    fn live_wgpu30_metal_atmosphere_compute_and_precip_pipelines() {
        assert_eq!(std::mem::size_of::<GpuAtmosphereUniforms>(), 256);

        let device = WgpuRenderDevice::new_or_fallback();
        let state = AtmosphereState::from_preset(WeatherPreset::PartlyCloudy);
        let receipt = validate_atmosphere_pipelines_on_device(&device, &state)
            .expect("ATMOSPHERE_WEATHER_WGSL must compile and execute cleanly on wgpu 30");

        if device.is_hardware_accelerated() {
            assert!(receipt.hardware_executed);
            assert!(receipt.precip_pipeline_validated);
            assert_eq!(receipt.panorama_texels_written, 64 * 32);
            assert!(
                receipt.zenith_luminance > 0.0 && receipt.zenith_luminance.is_finite(),
                "GPU panorama zenith luminance must be positive & finite, got {}",
                receipt.zenith_luminance
            );
            assert!(
                receipt.horizon_luminance > 0.0 && receipt.horizon_luminance.is_finite(),
                "GPU panorama horizon luminance must be positive & finite, got {}",
                receipt.horizon_luminance
            );
        }
    }
}
