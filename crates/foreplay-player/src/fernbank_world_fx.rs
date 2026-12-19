// SPDX-License-Identifier: MPL-2.0
//! Fernbank Convergence Atmosphere, Weather & Unified Fluid World FX (`MPL-2.0`).
//!
//! Connects [`foreplay_render::atmosphere::AtmosphereState`] and
//! [`foreplay_render::fluid_surface::UnifiedFluidWorld`] into `foreplay-player` for `--fernbank`
//! without altering Track H (`--hyper`) climate or rendering behavior.

use bevy_math::Vec2;
use foreplay_render::atmosphere::{AtmosphereState, WeatherPreset};
use foreplay_render::fabric_optics::FabricWeavePreset;
use foreplay_render::fluid_surface::{
    FluidSurfaceSample, LocalFluxBasin, OceanCascade6, RiverFlowSegment, SampleFluidSurface,
    UnifiedFluidWorld,
};
use foreplay_render::water::ShallowWaterGrid;

use crate::fernbank_cloth_vellum::FernbankClothAndVellumFx;

/// Canonical 6-preset Fernbank weather cycle mapped from Hyper's F4 weather index.
pub const FERNBANK_WEATHER_CYCLE: [WeatherPreset; 6] = [
    WeatherPreset::GoldenHour,
    WeatherPreset::Clear,
    WeatherPreset::PartlyCloudy,
    WeatherPreset::Overcast,
    WeatherPreset::RainStorm,
    WeatherPreset::SnowSquall,
];

/// Default weather transition blend duration in seconds.
pub const DEFAULT_WEATHER_BLEND_SECS: f32 = 4.0;

/// Representative world-space sample coordinate in Fernbank's open coastal ocean.
pub const FERNBANK_OCEAN_SAMPLE_POS: [f32; 3] = [200.0, 0.0, -80.0];

/// Representative world-space sample coordinate in Fernbank's village river thalweg.
pub const FERNBANK_RIVER_SAMPLE_POS: [f32; 3] = [-50.0, 0.0, 40.0];

/// Representative world-space sample coordinate in Fernbank's showcase FluxFluid pool.
pub const FERNBANK_POOL_SAMPLE_POS: [f32; 3] = [71.5, 0.0, -0.5];

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Maps a Hyper F4 weather index into Fernbank's 6 Convergence [`WeatherPreset`] states.
#[must_use]
pub const fn weather_preset_for_hyper_index(index: usize) -> WeatherPreset {
    FERNBANK_WEATHER_CYCLE[index % FERNBANK_WEATHER_CYCLE.len()]
}

/// Builds the default Fernbank [`UnifiedFluidWorld`] containing:
/// - a 6-cascade coastal ocean (`y = 0.0` mean sea level),
/// - a village river channel flowing east into the coastal estuary, and
/// - a local FluxFluid shallow-water showcase pool with an active initial ripple.
#[must_use]
pub fn build_fernbank_fluid_world() -> UnifiedFluidWorld {
    let mut world = UnifiedFluidWorld::new(OceanCascade6::calm_coastal(0.0));

    // Village river flowing east (+X) from inland highlands down to the coastal estuary.
    world.add_river(RiverFlowSegment::new(
        [-120.0, 40.0],
        [20.0, 40.0],
        3.8,
        0.2,
        7.0, // half_width (m)
        4.0, // bank_blend_width (m)
        2.2, // carve_depth (m)
        3.2, // flow_speed (m/s)
    ));

    // Showcase pool FluxFluid shallow-water basin covering x in [60..83], z in [-12..11].
    let mut pool_grid = ShallowWaterGrid::new(24, 24, 1.0, Vec2::new(60.0, -12.0), 1.6);
    for z in 0..pool_grid.height {
        for x in 0..pool_grid.width {
            pool_grid.set_bed_height(x, z, 4.2);
        }
    }
    pool_grid.add_water_splat(12, 12, 2.5, 0.35);
    world.add_flux_basin(LocalFluxBasin::new(pool_grid, 2.5));

    world
}

/// Live Fernbank Convergence Atmosphere, Weather & Unified Fluid World controller.
///
/// Smoothly interpolates [`AtmosphereState`] across F4 weather transitions at 120 Hz and advances
/// Fernbank's local FluxFluid shallow-water basins while exposing deterministic sky, PBR wetness,
/// and unified ocean/river/pool water queries.
#[derive(Clone, Debug)]
pub struct FernbankWorldFx {
    /// Preset from which the current weather transition started (equals `target_preset` once converged).
    pub current_preset: WeatherPreset,
    /// Active target weather preset.
    pub target_preset: WeatherPreset,
    /// Normalized transition progress in `[0.0, 1.0]`.
    pub blend_t: f32,
    /// Current smoothly interpolated Convergence atmosphere & weather state.
    pub atmosphere: AtmosphereState,
    /// Unified 6-cascade ocean + village river + showcase FluxFluid pool world.
    pub fluid: UnifiedFluidWorld,
    /// Convergence neural cloth, `6x6 -> 24x24` B-spline banner, zero-VRAM weave optics, and
    /// two-way Vellum splash basin coupled to live wind and PBR wetness.
    pub cloth_vellum: FernbankClothAndVellumFx,
    /// Snapshot of `atmosphere` captured when the active weather transition began.
    source_atmosphere: AtmosphereState,
    /// Duration of each weather preset cross-fade in seconds.
    blend_duration_secs: f32,
}

impl Default for FernbankWorldFx {
    fn default() -> Self {
        Self::new(WeatherPreset::GoldenHour)
    }
}

impl FernbankWorldFx {
    /// Create a new [`FernbankWorldFx`] initialized at `initial_preset` with the default
    /// Fernbank coastal ocean, village river, and showcase FluxFluid pool.
    #[must_use]
    pub fn new(initial_preset: WeatherPreset) -> Self {
        let atmosphere = AtmosphereState::from_preset(initial_preset);
        let mut cloth_vellum = FernbankClothAndVellumFx::new(FabricWeavePreset::LinenCrossHatch);
        cloth_vellum.sync_wetness(atmosphere.surface_pbr.wetness);
        let mut fx = Self {
            current_preset: initial_preset,
            target_preset: initial_preset,
            blend_t: 1.0,
            atmosphere,
            fluid: build_fernbank_fluid_world(),
            cloth_vellum,
            source_atmosphere: atmosphere,
            blend_duration_secs: DEFAULT_WEATHER_BLEND_SECS,
        };
        fx.sync_ocean_to_atmosphere();
        fx
    }

    /// Set the weather transition cross-fade duration in seconds (clamped to `>= 0.05`).
    pub fn set_blend_duration_secs(&mut self, secs: f32) {
        if secs.is_finite() {
            self.blend_duration_secs = secs.max(0.05);
        }
    }

    /// Transition smoothly to a specific [`WeatherPreset`].
    pub fn set_weather_preset(&mut self, preset: WeatherPreset) {
        if preset == self.target_preset {
            return;
        }
        if self.blend_t >= 1.0 {
            self.current_preset = self.target_preset;
        }
        self.source_atmosphere = self.atmosphere;
        self.target_preset = preset;
        self.blend_t = 0.0;
    }

    /// Map Hyper's F4 weather cycle index into Fernbank's 6 Convergence weather presets
    /// (`GoldenHour`, `Clear`, `PartlyCloudy`, `Overcast`, `RainStorm`, `SnowSquall`) and start a
    /// smooth transition if the target preset changed.
    pub fn set_weather_by_hyper_index(&mut self, index: usize) {
        self.set_weather_preset(weather_preset_for_hyper_index(index));
    }

    /// Advance weather interpolation, Hillaire panorama cache scheduling, wind-coupled ocean
    /// swell, and local FluxFluid shallow-water pools by `dt` seconds (designed for 120 Hz fixed
    /// stepping).
    pub fn step_120hz(&mut self, dt: f32) {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.25)
        } else {
            0.0
        };
        if dt <= 0.0 {
            return;
        }

        if self.blend_t < 1.0 {
            let step = dt / self.blend_duration_secs.max(0.05);
            self.blend_t = (self.blend_t + step).clamp(0.0, 1.0);
            let smooth_t = self.blend_t * self.blend_t * (3.0 - 2.0 * self.blend_t);
            let target_state = AtmosphereState::from_preset(self.target_preset);
            if self.blend_t >= 1.0 {
                self.current_preset = self.target_preset;
                self.atmosphere = target_state;
                self.source_atmosphere = target_state;
            } else {
                self.atmosphere =
                    AtmosphereState::lerp(&self.source_atmosphere, &target_state, smooth_t);
            }
        }

        self.atmosphere.panorama_cache.advance_frame();
        self.sync_ocean_to_atmosphere();

        for basin in &mut self.fluid.flux_basins {
            basin.grid.step(dt);
        }

        let wind = self.atmosphere.clouds.wind_velocity_mps;
        let wetness = self.pbr_wetness();
        self.cloth_vellum.step_120hz(dt, wind, wetness);
    }

    /// Evaluate linear RGB `(horizon_rgb, zenith_rgb)` derived from the live Hillaire spherical
    /// atmosphere transmittance, solar elevation/illuminance, cloud coverage, and storm density.
    #[must_use]
    pub fn sky_horizon_zenith_rgb(&self) -> ([f32; 3], [f32; 3]) {
        let atmo = &self.atmosphere;
        let sun_elev = atmo.sun_direction[1].clamp(0.0, 1.0);
        let sun_t = atmo
            .atmosphere
            .transmittance_to_space(0.0, sun_elev.max(0.05));
        let horizon_t = atmo.atmosphere.transmittance_to_space(0.0, 0.08);
        let zenith_t = atmo.atmosphere.transmittance_to_space(0.0, 1.0);

        let clear_zenith = [
            0.10 * zenith_t[0] + 0.06 * atmo.sun_illuminance[0] * sun_t[0],
            0.26 * zenith_t[1] + 0.10 * atmo.sun_illuminance[1] * sun_t[1],
            0.58 * zenith_t[2] + 0.16 * atmo.sun_illuminance[2] * sun_t[2],
        ];

        let low_sun = (1.0 - sun_elev * 2.5).clamp(0.0, 1.0);
        let clear_horizon = [
            0.38 * horizon_t[0] + atmo.sun_illuminance[0] * (0.28 + 0.42 * low_sun),
            0.48 * horizon_t[1] + atmo.sun_illuminance[1] * (0.26 + 0.20 * low_sun),
            0.62 * horizon_t[2] + atmo.sun_illuminance[2] * (0.22 - 0.12 * low_sun),
        ];

        let overcast = atmo.clouds.coverage.clamp(0.0, 1.0);
        let storm_darken = 1.0 - 0.35 * atmo.precipitation.density.clamp(0.0, 1.0);
        let sun_avg =
            (atmo.sun_illuminance[0] + atmo.sun_illuminance[1] + atmo.sun_illuminance[2]) / 3.0;
        let cloud_lum = (0.22 + 0.42 * sun_avg) * storm_darken;
        let overcast_zenith = [cloud_lum * 0.88, cloud_lum * 0.93, cloud_lum * 1.02];
        let overcast_horizon = [cloud_lum * 0.96, cloud_lum * 1.00, cloud_lum * 1.06];

        let cloud_mix = (overcast * 0.85).clamp(0.0, 0.90);
        let horizon = [
            lerp_f32(clear_horizon[0], overcast_horizon[0], cloud_mix).clamp(0.0, 1.0),
            lerp_f32(clear_horizon[1], overcast_horizon[1], cloud_mix).clamp(0.0, 1.0),
            lerp_f32(clear_horizon[2], overcast_horizon[2], cloud_mix).clamp(0.0, 1.0),
        ];
        let zenith = [
            lerp_f32(clear_zenith[0], overcast_zenith[0], cloud_mix).clamp(0.0, 1.0),
            lerp_f32(clear_zenith[1], overcast_zenith[1], cloud_mix).clamp(0.0, 1.0),
            lerp_f32(clear_zenith[2], overcast_zenith[2], cloud_mix).clamp(0.0, 1.0),
        ];
        (horizon, zenith)
    }

    /// Current interpolated PBR surface wetness in `[0.0, 1.0]`.
    #[must_use]
    pub fn pbr_wetness(&self) -> f32 {
        self.atmosphere.surface_pbr.wetness.clamp(0.0, 1.0)
    }

    /// Sample the unified Fernbank fluid surface (6-cascade ocean, village river, or showcase
    /// FluxFluid pool) at world `pos = [x, y, z]` and `time_secs`.
    #[must_use]
    pub fn sample_water(&self, pos: [f32; 3], time_secs: f32) -> FluidSurfaceSample {
        self.fluid.sample_fluid_surface(pos, time_secs)
    }

    fn sync_ocean_to_atmosphere(&mut self) {
        let w = self.atmosphere.clouds.wind_velocity_mps;
        let wind_speed = (w[0] * w[0] + w[2] * w[2]).sqrt().clamp(4.0, 24.0);
        let wind_norm = ((wind_speed - 4.0) / 20.0).clamp(0.0, 1.0);
        self.fluid.ocean.wind_speed = wind_speed;
        self.fluid.ocean.swell_scale = lerp_f32(0.35, 1.35, wind_norm);
        self.fluid.ocean.choppiness = lerp_f32(0.65, 1.20, wind_norm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_render::fluid_surface::FluidDomain;

    const DT_120HZ: f32 = 1.0 / 120.0;

    #[test]
    fn weather_preset_cycling_and_smooth_lerp_convergence() {
        let mut fx = FernbankWorldFx::default();
        assert_eq!(fx.current_preset, WeatherPreset::GoldenHour);
        assert_eq!(fx.target_preset, WeatherPreset::GoldenHour);
        assert!((fx.blend_t - 1.0).abs() < 1e-6);

        // Verify all 6 Hyper F4 weather indices map to the full Convergence preset cycle.
        let expected = [
            WeatherPreset::GoldenHour,
            WeatherPreset::Clear,
            WeatherPreset::PartlyCloudy,
            WeatherPreset::Overcast,
            WeatherPreset::RainStorm,
            WeatherPreset::SnowSquall,
        ];
        for (idx, preset) in expected.iter().enumerate() {
            assert_eq!(weather_preset_for_hyper_index(idx), *preset);
            assert_eq!(weather_preset_for_hyper_index(idx + 6), *preset);
        }

        // Transition GoldenHour -> RainStorm and verify monotonic smooth convergence.
        fx.set_weather_by_hyper_index(4);
        assert_eq!(fx.current_preset, WeatherPreset::GoldenHour);
        assert_eq!(fx.target_preset, WeatherPreset::RainStorm);
        assert_eq!(fx.blend_t, 0.0);

        let initial_clouds = fx.atmosphere.clouds.coverage;
        for _ in 0..240 {
            fx.step_120hz(DT_120HZ);
        }
        // Halfway through 4.0s blend: strictly between GoldenHour and RainStorm.
        assert!(fx.blend_t > 0.45 && fx.blend_t < 0.55);
        assert!(fx.atmosphere.clouds.coverage > initial_clouds + 0.15);
        assert!(fx.atmosphere.clouds.coverage < 0.90);

        // Complete the blend.
        for _ in 0..260 {
            fx.step_120hz(DT_120HZ);
        }
        assert!((fx.blend_t - 1.0).abs() < 1e-6);
        assert_eq!(fx.current_preset, WeatherPreset::RainStorm);
        let storm = AtmosphereState::from_preset(WeatherPreset::RainStorm);
        assert!((fx.atmosphere.clouds.coverage - storm.clouds.coverage).abs() < 1e-5);
        assert!((fx.atmosphere.sun_illuminance[0] - storm.sun_illuminance[0]).abs() < 1e-5);

        // Sky colors must remain finite and normalized in [0, 1].
        let (horizon, zenith) = fx.sky_horizon_zenith_rgb();
        for c in horizon.iter().chain(zenith.iter()) {
            assert!(c.is_finite() && (0.0..=1.0).contains(c));
        }
    }

    #[test]
    fn wetness_rises_during_rainstorm_and_dries_in_golden_hour() {
        let mut fx = FernbankWorldFx::new(WeatherPreset::GoldenHour);
        let dry_start = fx.pbr_wetness();
        assert!(
            dry_start < 0.1,
            "GoldenHour should start dry, got {dry_start}"
        );

        // Switch to RainStorm (index 4) and step for 4.5s at 120 Hz.
        fx.set_weather_by_hyper_index(4);
        let mut prev_wet = dry_start;
        for _ in 0..540 {
            fx.step_120hz(DT_120HZ);
            let w = fx.pbr_wetness();
            assert!(
                w + 1e-6 >= prev_wet,
                "wetness should rise monotonically during RainStorm: {prev_wet} -> {w}"
            );
            prev_wet = w;
        }
        let soaked = fx.pbr_wetness();
        assert!(
            soaked > 0.9,
            "RainStorm should soak PBR surfaces (>0.9), got {soaked}"
        );

        // Switch back to GoldenHour (index 0) and verify drying + warm horizon return.
        fx.set_weather_by_hyper_index(0);
        let mut prev_dry = soaked;
        for _ in 0..540 {
            fx.step_120hz(DT_120HZ);
            let w = fx.pbr_wetness();
            assert!(
                w <= prev_dry + 1e-6,
                "wetness should dry monotonically during GoldenHour: {prev_dry} -> {w}"
            );
            prev_dry = w;
        }
        assert!(
            fx.pbr_wetness() < 0.1,
            "GoldenHour should dry PBR surfaces (<0.1), got {}",
            fx.pbr_wetness()
        );
        let (golden_horizon, _golden_zenith) = fx.sky_horizon_zenith_rgb();
        assert!(
            golden_horizon[0] > golden_horizon[2],
            "GoldenHour horizon should be warmer (R > B), got {golden_horizon:?}"
        );
    }

    #[test]
    fn unified_water_sampling_across_ocean_river_and_pool() {
        let mut fx = FernbankWorldFx::new(WeatherPreset::RainStorm);
        for _ in 0..30 {
            fx.step_120hz(DT_120HZ);
        }

        // 1. Coastal 6-cascade ocean.
        let ocean = fx.sample_water(FERNBANK_OCEAN_SAMPLE_POS, 2.5);
        assert_eq!(ocean.domain, FluidDomain::Ocean);
        assert!(ocean.height.is_finite() && ocean.height.abs() < 4.0);
        let ocean_n_len =
            (ocean.normal[0].powi(2) + ocean.normal[1].powi(2) + ocean.normal[2].powi(2)).sqrt();
        assert!((ocean_n_len - 1.0).abs() < 1e-4 && ocean.normal[1] > 0.0);
        assert!((0.0..=1.0).contains(&ocean.foam_density));

        // 2. Village river segment flowing east (+X).
        let river = fx.sample_water(FERNBANK_RIVER_SAMPLE_POS, 2.5);
        assert_eq!(river.domain, FluidDomain::River);
        assert!(
            (river.height - 2.0).abs() < 0.25,
            "expected village river height near 2.0m, got {}",
            river.height
        );
        assert!(
            river.flow_velocity[0] > 2.5,
            "expected strong +X downstream velocity, got {:?}",
            river.flow_velocity
        );
        let river_n_len =
            (river.normal[0].powi(2) + river.normal[1].powi(2) + river.normal[2].powi(2)).sqrt();
        assert!((river_n_len - 1.0).abs() < 1e-4 && river.normal[1] > 0.0);
        assert!((0.0..=1.0).contains(&river.foam_density));

        // 3. Showcase FluxFluid shallow-water pool overriding elevation near 5.8m.
        let pool = fx.sample_water(FERNBANK_POOL_SAMPLE_POS, 2.5);
        assert_eq!(pool.domain, FluidDomain::LocalFluxPool);
        assert!(
            pool.height > 5.5 && pool.height < 6.5,
            "expected showcase pool elevation near 5.8m, got {}",
            pool.height
        );
        let pool_n_len =
            (pool.normal[0].powi(2) + pool.normal[1].powi(2) + pool.normal[2].powi(2)).sqrt();
        assert!((pool_n_len - 1.0).abs() < 1e-4 && pool.normal[1] > 0.0);
        assert!((0.0..=1.0).contains(&pool.foam_density));
    }

    #[test]
    fn fernbank_world_fx_is_bit_deterministic() {
        fn run_scenario() -> (
            AtmosphereState,
            ([f32; 3], [f32; 3]),
            f32,
            FluidSurfaceSample,
            FluidSurfaceSample,
            FluidSurfaceSample,
        ) {
            let mut fx = FernbankWorldFx::default();
            fx.set_weather_by_hyper_index(4); // RainStorm
            for _ in 0..180 {
                fx.step_120hz(DT_120HZ);
            }
            fx.set_weather_by_hyper_index(5); // SnowSquall mid-blend
            for _ in 0..180 {
                fx.step_120hz(DT_120HZ);
            }
            (
                fx.atmosphere,
                fx.sky_horizon_zenith_rgb(),
                fx.pbr_wetness(),
                fx.sample_water(FERNBANK_OCEAN_SAMPLE_POS, 3.0),
                fx.sample_water(FERNBANK_RIVER_SAMPLE_POS, 3.0),
                fx.sample_water(FERNBANK_POOL_SAMPLE_POS, 3.0),
            )
        }

        let run_a = run_scenario();
        let run_b = run_scenario();
        assert_eq!(run_a, run_b);
    }

    #[test]
    fn rainstorm_darkens_cloth_vellum_albedo_deterministically() {
        fn run_weather_cloth_trace() -> ([f32; 3], [f32; 3], [f32; 3], f32, f32) {
            let mut fx = FernbankWorldFx::new(WeatherPreset::GoldenHour);
            for _ in 0..30 {
                fx.step_120hz(DT_120HZ);
            }
            let golden_albedo = fx.cloth_vellum.effective_diffuse_albedo();
            let golden_scale = fx.cloth_vellum.snapshot().wet_albedo_scale;

            let mut clear_fx = FernbankWorldFx::new(WeatherPreset::Clear);
            for _ in 0..30 {
                clear_fx.step_120hz(DT_120HZ);
            }
            let clear_albedo = clear_fx.cloth_vellum.effective_diffuse_albedo();

            fx.set_weather_preset(WeatherPreset::RainStorm);
            for _ in 0..540 {
                fx.step_120hz(DT_120HZ);
            }
            let storm_snap = fx.cloth_vellum.snapshot();
            assert!(storm_snap.finite);
            assert_eq!(storm_snap.external_weave_texture_bytes, 0);

            (
                golden_albedo,
                clear_albedo,
                storm_snap.effective_diffuse_albedo,
                golden_scale,
                storm_snap.wet_albedo_scale,
            )
        }

        let run_a = run_weather_cloth_trace();
        let run_b = run_weather_cloth_trace();
        assert_eq!(run_a, run_b);

        let (golden_albedo, clear_albedo, storm_albedo, golden_scale, storm_scale) = run_a;
        for ch in 0..3 {
            assert!(
                storm_albedo[ch] < golden_albedo[ch],
                "RainStorm channel {ch} should be darker than GoldenHour: {} vs {}",
                storm_albedo[ch],
                golden_albedo[ch]
            );
            assert!(
                storm_albedo[ch] < clear_albedo[ch],
                "RainStorm channel {ch} should be darker than Clear: {} vs {}",
                storm_albedo[ch],
                clear_albedo[ch]
            );
        }
        assert!(
            storm_scale < golden_scale,
            "RainStorm wet_albedo_scale ({storm_scale}) should be strictly lower than GoldenHour ({golden_scale})"
        );
    }
}
