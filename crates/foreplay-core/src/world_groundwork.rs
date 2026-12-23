// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared World Groundwork: authoritative weather state, surface collider
//! material registry, and zero-allocation canonical gameplay event bus.
//!
//! Designed as a single source of truth so rendering (sky, clouds, rain, snow,
//! puddles, ocean chop, fog), physics (friction, restitution, penetration),
//! audio, VFX, terrain tracks, and camera trauma all consume identical state
//! and events.

use bevy_ecs::prelude::Resource;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of events retained in the fixed-size [`GameplayEventBus`] ring buffer.
pub const MAX_EVENTS: usize = 128;

// ============================================================================
// 1. Shared World Weather
// ============================================================================

/// Canonical weather presets for deterministic world atmosphere transitions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherPreset {
    #[default]
    ClearCoastal,
    GoldenHour,
    MonsoonStorm,
    AlpineBlizzard,
    CoastalFog,
    /// Grey, dry overcast: full cloud deck, flat light, damp air.
    Overcast,
    /// Steady coastal rain without the storm's wind and lightning.
    CoastalRain,
}

/// Single authoritative weather state driving sky, clouds, precipitation,
/// wind, puddles, surf chop, fog, temperature, and solar ephemeris.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedWorldWeather {
    /// Active target weather preset.
    pub preset: WeatherPreset,
    /// Cloud coverage fraction in `[0.0, 1.0]`.
    pub cloud_coverage: f32,
    /// Rain precipitation intensity in `[0.0, 1.0]`.
    pub rain_intensity: f32,
    /// Snow precipitation intensity in `[0.0, 1.0]`.
    pub snow_intensity: f32,
    /// World-space wind velocity vector in meters/second `[x, y, z]`.
    pub wind_vector: [f32; 3],
    /// Surface puddle wetness in `[0.0, 1.0]`.
    pub puddle_wetness: f32,
    /// Ocean/surf chop intensity in `[0.0, 1.0]`.
    pub surf_chop: f32,
    /// Exponential atmospheric fog density in `[0.0, 1.0]`.
    pub fog_density: f32,
    /// Ambient air temperature in degrees Celsius.
    pub temperature_c: f32,
    /// Sun elevation angle above the horizon in degrees `[-90.0, 90.0]`.
    pub sun_elevation_deg: f32,
    /// Sun compass azimuth angle in degrees `[0.0, 360.0)`.
    pub sun_azimuth_deg: f32,
    /// Linear RGB atmospheric sky tint.
    pub sky_tint: [f32; 3],
    /// Exponential smoothing rate (1/seconds) used by [`Self::step`].
    pub transition_rate_hz: f32,
    /// Accumulated deterministic simulation time in seconds.
    pub elapsed_seconds: f64,
}

impl Default for SharedWorldWeather {
    fn default() -> Self {
        Self::from_preset(WeatherPreset::ClearCoastal)
    }
}

impl WeatherPreset {
    /// Returns the canonical steady-state [`SharedWorldWeather`] for this preset.
    #[must_use]
    pub const fn state(self) -> SharedWorldWeather {
        match self {
            Self::ClearCoastal => SharedWorldWeather {
                preset: Self::ClearCoastal,
                cloud_coverage: 0.18,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                wind_vector: [3.2, 0.0, 1.4],
                puddle_wetness: 0.04,
                surf_chop: 0.25,
                fog_density: 0.04,
                temperature_c: 22.0,
                sun_elevation_deg: 52.0,
                sun_azimuth_deg: 145.0,
                sky_tint: [0.42, 0.68, 0.98],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::GoldenHour => SharedWorldWeather {
                preset: Self::GoldenHour,
                cloud_coverage: 0.32,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                wind_vector: [2.1, 0.0, -0.8],
                puddle_wetness: 0.08,
                surf_chop: 0.18,
                fog_density: 0.12,
                temperature_c: 19.5,
                sun_elevation_deg: 9.5,
                sun_azimuth_deg: 258.0,
                sky_tint: [1.0, 0.58, 0.28],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::MonsoonStorm => SharedWorldWeather {
                preset: Self::MonsoonStorm,
                cloud_coverage: 0.96,
                rain_intensity: 0.92,
                snow_intensity: 0.0,
                wind_vector: [-14.5, -1.2, 9.8],
                puddle_wetness: 0.95,
                surf_chop: 0.92,
                fog_density: 0.42,
                temperature_c: 15.0,
                sun_elevation_deg: 28.0,
                sun_azimuth_deg: 190.0,
                sky_tint: [0.22, 0.27, 0.34],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::AlpineBlizzard => SharedWorldWeather {
                preset: Self::AlpineBlizzard,
                cloud_coverage: 0.94,
                rain_intensity: 0.0,
                snow_intensity: 0.95,
                wind_vector: [12.0, -1.8, -11.5],
                puddle_wetness: 0.15,
                surf_chop: 0.68,
                fog_density: 0.62,
                temperature_c: -11.0,
                sun_elevation_deg: 22.0,
                sun_azimuth_deg: 120.0,
                sky_tint: [0.68, 0.76, 0.86],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::CoastalFog => SharedWorldWeather {
                preset: Self::CoastalFog,
                cloud_coverage: 0.78,
                rain_intensity: 0.08,
                snow_intensity: 0.0,
                wind_vector: [1.8, 0.0, 2.4],
                puddle_wetness: 0.38,
                surf_chop: 0.30,
                fog_density: 0.84,
                temperature_c: 12.5,
                sun_elevation_deg: 34.0,
                sun_azimuth_deg: 108.0,
                sky_tint: [0.64, 0.70, 0.74],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::Overcast => SharedWorldWeather {
                preset: Self::Overcast,
                cloud_coverage: 0.86,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                wind_vector: [4.6, 0.0, -2.8],
                puddle_wetness: 0.12,
                surf_chop: 0.42,
                fog_density: 0.22,
                temperature_c: 18.0,
                sun_elevation_deg: 40.0,
                sun_azimuth_deg: 150.0,
                sky_tint: [0.58, 0.63, 0.70],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
            Self::CoastalRain => SharedWorldWeather {
                preset: Self::CoastalRain,
                cloud_coverage: 0.92,
                rain_intensity: 0.55,
                snow_intensity: 0.0,
                wind_vector: [6.8, -0.6, -4.2],
                puddle_wetness: 0.72,
                surf_chop: 0.58,
                fog_density: 0.34,
                temperature_c: 16.5,
                sun_elevation_deg: 36.0,
                sun_azimuth_deg: 150.0,
                sky_tint: [0.36, 0.41, 0.48],
                transition_rate_hz: 0.5,
                elapsed_seconds: 0.0,
            },
        }
    }

    /// Whether the preset has a thunderstorm (lightning and thunder).
    #[must_use]
    pub const fn has_lightning(self) -> bool {
        matches!(self, Self::MonsoonStorm)
    }
}

/// Solar elevation and compass azimuth (degrees) for a local solar `hour`
/// (0..24), a site `latitude_deg` and the sun's `declination_deg`
/// (+23.4 midsummer, 0 equinox). Azimuth is measured from north (+Z)
/// towards east (+X), so sunrise lies near 90 deg and sunset near 270 deg.
#[must_use]
pub fn solar_angles(hour: f32, latitude_deg: f32, declination_deg: f32) -> (f32, f32) {
    let h = ((hour - 12.0) * 15.0).to_radians();
    let lat = latitude_deg.to_radians();
    let dec = declination_deg.to_radians();
    let sin_el = libm::sinf(lat) * libm::sinf(dec) + libm::cosf(lat) * libm::cosf(dec) * libm::cosf(h);
    let el = libm::asinf(sin_el.clamp(-1.0, 1.0));
    // azimuth from north, clockwise (east positive)
    let y = -libm::sinf(h) * libm::cosf(dec);
    let x = libm::cosf(lat) * libm::sinf(dec) - libm::sinf(lat) * libm::cosf(dec) * libm::cosf(h);
    let az = libm::atan2f(y, x).to_degrees().rem_euclid(360.0);
    (el.to_degrees(), az)
}

impl SharedWorldWeather {
    /// Advance toward `target_preset` like [`Self::step`], but keep the sun
    /// on the clock: elevation and azimuth come from [`solar_angles`] for
    /// `hour`, not from the preset (presets carry a representative sun for
    /// standalone use).
    pub fn step_with_clock(&mut self, dt: f32, target_preset: WeatherPreset, hour: f32, latitude_deg: f32, declination_deg: f32) {
        self.step(dt, target_preset);
        let (el, az) = solar_angles(hour, latitude_deg, declination_deg);
        self.sun_elevation_deg = el;
        self.sun_azimuth_deg = az;
    }

    /// Constructs an initialized weather state matching `preset`.
    #[must_use]
    pub const fn from_preset(preset: WeatherPreset) -> Self {
        preset.state()
    }

    /// Smoothly and deterministically advances weather state toward `target_preset`
    /// over `dt` seconds.
    ///
    /// Uses exponential smoothing `alpha = 1 - exp(-rate * dt)` so transitions are
    /// framerate-independent and strictly monotonic without overshoot.
    pub fn step(&mut self, dt: f32, target_preset: WeatherPreset) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let target = target_preset.state();
        self.preset = target_preset;
        self.elapsed_seconds += f64::from(dt);

        let rate = self.transition_rate_hz.clamp(0.01, 20.0);
        let alpha = (1.0 - libm::expf(-rate * dt)).clamp(0.0, 1.0);

        self.cloud_coverage =
            lerp_clamped(self.cloud_coverage, target.cloud_coverage, alpha, 0.0, 1.0);
        self.rain_intensity =
            lerp_clamped(self.rain_intensity, target.rain_intensity, alpha, 0.0, 1.0);
        self.snow_intensity =
            lerp_clamped(self.snow_intensity, target.snow_intensity, alpha, 0.0, 1.0);

        for i in 0..3 {
            self.wind_vector[i] = lerp(self.wind_vector[i], target.wind_vector[i], alpha);
            self.sky_tint[i] = lerp_clamped(self.sky_tint[i], target.sky_tint[i], alpha, 0.0, 4.0);
        }

        // Physical coupling: puddles accumulate faster during active rain and dry smoothly when clear.
        let wetness_rate = if target.puddle_wetness > self.puddle_wetness {
            rate * (1.0 + 0.5 * self.rain_intensity)
        } else {
            rate * (0.75 + 0.02 * self.temperature_c.max(0.0))
        };
        let wetness_alpha = (1.0 - libm::expf(-wetness_rate * dt)).clamp(0.0, 1.0);
        self.puddle_wetness = lerp_clamped(
            self.puddle_wetness,
            target.puddle_wetness,
            wetness_alpha,
            0.0,
            1.0,
        );

        self.surf_chop = lerp_clamped(self.surf_chop, target.surf_chop, alpha, 0.0, 1.0);
        self.fog_density = lerp_clamped(self.fog_density, target.fog_density, alpha, 0.0, 1.0);
        self.temperature_c = lerp(self.temperature_c, target.temperature_c, alpha);
        self.sun_elevation_deg = lerp_clamped(
            self.sun_elevation_deg,
            target.sun_elevation_deg,
            alpha,
            -90.0,
            90.0,
        );
        self.sun_azimuth_deg = lerp_angle_deg(self.sun_azimuth_deg, target.sun_azimuth_deg, alpha);
    }

    /// Returns the unit vector pointing toward the sun in right-handed Y-up world space.
    #[must_use]
    pub fn sun_direction(&self) -> [f32; 3] {
        let elev = self.sun_elevation_deg.to_radians();
        let azim = self.sun_azimuth_deg.to_radians();
        let cos_e = libm::cosf(elev);
        [
            cos_e * libm::sinf(azim),
            libm::sinf(elev),
            cos_e * libm::cosf(azim),
        ]
    }

    /// Returns scalar horizontal + vertical wind speed in meters/second.
    #[must_use]
    pub fn wind_speed_mps(&self) -> f32 {
        let [x, y, z] = self.wind_vector;
        libm::sqrtf(x * x + y * y + z * z)
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_clamped(a: f32, b: f32, t: f32, min_v: f32, max_v: f32) -> f32 {
    lerp(a, b, t).clamp(min_v, max_v)
}

#[inline]
fn lerp_angle_deg(from_deg: f32, to_deg: f32, t: f32) -> f32 {
    let mut delta = (to_deg - from_deg).rem_euclid(360.0);
    if delta > 180.0 {
        delta -= 360.0;
    }
    (from_deg + delta * t).rem_euclid(360.0)
}

// ============================================================================
// 2. Surface Collider Registry
// ============================================================================

/// Acoustic response classification for footsteps, impacts, and tire roll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceAcousticTag {
    DrySand,
    WetSand,
    #[default]
    Stone,
    Foliage,
    Timber,
    Metallic,
    PowderSnow,
    GlacialIce,
    Pavement,
    WaterSplash,
}

/// Physical surface material assigned to world colliders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColliderSurfaceType {
    DrySand,
    WetSand,
    #[default]
    Rock,
    Grass,
    Wood,
    Metal,
    Snow,
    Ice,
    Asphalt,
    ShallowWater,
}

/// Physical, acoustic, and VFX properties of a collider surface material.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMaterialProperties {
    /// Static Coulomb friction coefficient.
    pub static_friction: f32,
    /// Kinetic/sliding Coulomb friction coefficient.
    pub kinetic_friction: f32,
    /// Coefficient of restitution (bounciness) in `[0.0, 1.0]`.
    pub restitution: f32,
    /// Acoustic material tag for foley/impact audio routing.
    pub acoustic_tag: SurfaceAcousticTag,
    /// Linear RGBA particle kickup tint (dust, spray, snow plume, sparks).
    pub kickup_color: [f32; 4],
    /// Nominal sink/carve penetration depth in meters for footsteps and tires.
    pub penetration_depth_m: f32,
}

impl ColliderSurfaceType {
    /// Returns the baseline dry/nominal physical properties of this surface type.
    #[must_use]
    pub const fn properties(self) -> SurfaceMaterialProperties {
        match self {
            Self::DrySand => SurfaceMaterialProperties {
                static_friction: 0.68,
                kinetic_friction: 0.56,
                restitution: 0.05,
                acoustic_tag: SurfaceAcousticTag::DrySand,
                kickup_color: [0.84, 0.75, 0.56, 0.85],
                penetration_depth_m: 0.045,
            },
            Self::WetSand => SurfaceMaterialProperties {
                static_friction: 0.58,
                kinetic_friction: 0.46,
                restitution: 0.06,
                acoustic_tag: SurfaceAcousticTag::WetSand,
                kickup_color: [0.52, 0.44, 0.32, 0.90],
                penetration_depth_m: 0.028,
            },
            Self::Rock => SurfaceMaterialProperties {
                static_friction: 0.82,
                kinetic_friction: 0.68,
                restitution: 0.22,
                acoustic_tag: SurfaceAcousticTag::Stone,
                kickup_color: [0.54, 0.52, 0.50, 0.72],
                penetration_depth_m: 0.0,
            },
            Self::Grass => SurfaceMaterialProperties {
                static_friction: 0.72,
                kinetic_friction: 0.58,
                restitution: 0.10,
                acoustic_tag: SurfaceAcousticTag::Foliage,
                kickup_color: [0.34, 0.52, 0.22, 0.80],
                penetration_depth_m: 0.015,
            },
            Self::Wood => SurfaceMaterialProperties {
                static_friction: 0.64,
                kinetic_friction: 0.48,
                restitution: 0.28,
                acoustic_tag: SurfaceAcousticTag::Timber,
                kickup_color: [0.58, 0.42, 0.26, 0.75],
                penetration_depth_m: 0.002,
            },
            Self::Metal => SurfaceMaterialProperties {
                static_friction: 0.54,
                kinetic_friction: 0.40,
                restitution: 0.42,
                acoustic_tag: SurfaceAcousticTag::Metallic,
                kickup_color: [1.0, 0.82, 0.48, 0.95],
                penetration_depth_m: 0.0,
            },
            Self::Snow => SurfaceMaterialProperties {
                static_friction: 0.42,
                kinetic_friction: 0.26,
                restitution: 0.04,
                acoustic_tag: SurfaceAcousticTag::PowderSnow,
                kickup_color: [0.92, 0.95, 1.0, 0.92],
                penetration_depth_m: 0.095,
            },
            Self::Ice => SurfaceMaterialProperties {
                static_friction: 0.12,
                kinetic_friction: 0.05,
                restitution: 0.30,
                acoustic_tag: SurfaceAcousticTag::GlacialIce,
                kickup_color: [0.80, 0.92, 1.0, 0.88],
                penetration_depth_m: 0.003,
            },
            Self::Asphalt => SurfaceMaterialProperties {
                static_friction: 0.92,
                kinetic_friction: 0.78,
                restitution: 0.18,
                acoustic_tag: SurfaceAcousticTag::Pavement,
                kickup_color: [0.32, 0.33, 0.35, 0.68],
                penetration_depth_m: 0.0,
            },
            Self::ShallowWater => SurfaceMaterialProperties {
                static_friction: 0.35,
                kinetic_friction: 0.24,
                restitution: 0.02,
                acoustic_tag: SurfaceAcousticTag::WaterSplash,
                kickup_color: [0.76, 0.88, 0.96, 0.85],
                penetration_depth_m: 0.12,
            },
        }
    }

    /// Modulates surface properties using the active [`SharedWorldWeather`]
    /// (e.g. wet pavement/rock loses traction, heavy snow deepens penetration).
    #[must_use]
    pub fn properties_with_weather(
        self,
        weather: &SharedWorldWeather,
    ) -> SurfaceMaterialProperties {
        let mut props = self.properties();
        let wetness = weather.puddle_wetness.clamp(0.0, 1.0);

        match self {
            Self::Asphalt | Self::Rock | Self::Wood | Self::Metal => {
                let friction_scale = 1.0 - 0.35 * wetness;
                props.static_friction *= friction_scale;
                props.kinetic_friction *= friction_scale;
            }
            Self::DrySand if wetness > 0.35 => {
                let wet = Self::WetSand.properties();
                let t = ((wetness - 0.35) / 0.65).clamp(0.0, 1.0);
                props.static_friction = lerp(props.static_friction, wet.static_friction, t);
                props.kinetic_friction = lerp(props.kinetic_friction, wet.kinetic_friction, t);
                props.penetration_depth_m =
                    lerp(props.penetration_depth_m, wet.penetration_depth_m, t);
                props.acoustic_tag = SurfaceAcousticTag::WetSand;
            }
            Self::Snow => {
                props.penetration_depth_m += 0.05 * weather.snow_intensity.clamp(0.0, 1.0);
            }
            _ => {}
        }

        props
    }
}

/// Registry mapping collider IDs to their physical [`ColliderSurfaceType`]
/// and optional per-collider property overrides.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct SurfaceColliderRegistry {
    surfaces: BTreeMap<u64, ColliderSurfaceType>,
    overrides: BTreeMap<u64, SurfaceMaterialProperties>,
}

impl SurfaceColliderRegistry {
    /// Creates an empty collider surface registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Assigns a [`ColliderSurfaceType`] to `collider_id`, clearing any prior override.
    pub fn register(&mut self, collider_id: u64, surface: ColliderSurfaceType) {
        self.surfaces.insert(collider_id, surface);
        self.overrides.remove(&collider_id);
    }

    /// Assigns a [`ColliderSurfaceType`] with custom [`SurfaceMaterialProperties`] to `collider_id`.
    pub fn register_with_override(
        &mut self,
        collider_id: u64,
        surface: ColliderSurfaceType,
        properties: SurfaceMaterialProperties,
    ) {
        self.surfaces.insert(collider_id, surface);
        self.overrides.insert(collider_id, properties);
    }

    /// Removes `collider_id` from the registry. Returns its previous surface type if present.
    pub fn unregister(&mut self, collider_id: u64) -> Option<ColliderSurfaceType> {
        self.overrides.remove(&collider_id);
        self.surfaces.remove(&collider_id)
    }

    /// Looks up the assigned [`ColliderSurfaceType`] for `collider_id`, defaulting to [`ColliderSurfaceType::Rock`].
    #[must_use]
    pub fn surface_type(&self, collider_id: u64) -> ColliderSurfaceType {
        self.surfaces
            .get(&collider_id)
            .copied()
            .unwrap_or(ColliderSurfaceType::Rock)
    }

    /// Returns the effective [`SurfaceMaterialProperties`] for `collider_id`.
    #[must_use]
    pub fn properties(&self, collider_id: u64) -> SurfaceMaterialProperties {
        if let Some(custom) = self.overrides.get(&collider_id) {
            return *custom;
        }
        self.surface_type(collider_id).properties()
    }

    /// Returns weather-modulated [`SurfaceMaterialProperties`] for `collider_id`.
    #[must_use]
    pub fn properties_under_weather(
        &self,
        collider_id: u64,
        weather: &SharedWorldWeather,
    ) -> SurfaceMaterialProperties {
        if let Some(custom) = self.overrides.get(&collider_id) {
            return *custom;
        }
        self.surface_type(collider_id)
            .properties_with_weather(weather)
    }

    /// Number of registered colliders.
    #[must_use]
    pub fn len(&self) -> usize {
        self.surfaces.len()
    }

    /// Returns `true` when no colliders are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }

    /// Clears all registered colliders and overrides.
    pub fn clear(&mut self) {
        self.surfaces.clear();
        self.overrides.clear();
    }
}

// ============================================================================
// 3. Zero-Allocation Fixed-Ring Gameplay Event Bus
// ============================================================================

/// Canonical gameplay event consumed identically by audio, VFX, terrain tracks,
/// and camera trauma subscribers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GameplayEvent {
    Footstep {
        entity_id: u64,
        position: [f32; 3],
        surface: ColliderSurfaceType,
        speed_mps: f32,
        is_left_foot: bool,
    },
    Landing {
        entity_id: u64,
        position: [f32; 3],
        surface: ColliderSurfaceType,
        impact_speed_mps: f32,
    },
    WaterEntry {
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
        radius_m: f32,
    },
    WaterExit {
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
    },
    WeaponFire {
        entity_id: u64,
        muzzle_pos: [f32; 3],
        direction: [f32; 3],
        weapon_id: u32,
        recoil_impulse: f32,
    },
    MeleeHit {
        attacker_id: u64,
        target_id: u64,
        position: [f32; 3],
        surface: ColliderSurfaceType,
        damage: f32,
        heavy: bool,
    },
    Parry {
        defender_id: u64,
        attacker_id: u64,
        position: [f32; 3],
        perfect: bool,
    },
    VehicleImpact {
        vehicle_id: u64,
        position: [f32; 3],
        normal: [f32; 3],
        surface: ColliderSurfaceType,
        impulse: f32,
    },
    SnowCarve {
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
        depth_m: f32,
        width_m: f32,
    },
    WaterfallSplash {
        emitter_id: u64,
        position: [f32; 3],
        flow_rate: f32,
        radius_m: f32,
    },
}

/// Sequenced envelope stored inside [`GameplayEventBus`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameplayEventRecord {
    /// Monotonically increasing event sequence number (starts at 0).
    pub seq: u64,
    /// Simulation tick on which the event was published.
    pub tick: u64,
    /// Canonical event payload.
    pub event: GameplayEvent,
}

/// Independent subscriber read cursor for [`GameplayEventBus`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameplayEventCursor {
    /// Next sequence number this subscriber expects to read.
    pub next_seq: u64,
    /// Cumulative number of events overwritten before this subscriber drained them.
    pub dropped_count: u64,
}

/// Zero-allocation fixed-ring event bus (`MAX_EVENTS = 128`) carrying canonical
/// [`GameplayEvent`] records for multi-subscriber fan-out.
#[derive(Resource, Clone, Debug)]
pub struct GameplayEventBus {
    ring: [Option<GameplayEventRecord>; MAX_EVENTS],
    write_seq: u64,
    current_tick: u64,
}

impl Default for GameplayEventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl GameplayEventBus {
    /// Creates an empty zero-allocation fixed-ring event bus.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ring: [None; MAX_EVENTS],
            write_seq: 0,
            current_tick: 0,
        }
    }

    /// Updates the current simulation tick stamped onto newly published events.
    pub fn set_tick(&mut self, tick: u64) {
        self.current_tick = tick;
    }

    /// Publishes an event into the ring buffer without heap allocation and
    /// returns its monotonically increasing sequence number.
    pub fn publish(&mut self, event: GameplayEvent) -> u64 {
        let seq = self.write_seq;
        let slot = (seq as usize) % MAX_EVENTS;
        self.ring[slot] = Some(GameplayEventRecord {
            seq,
            tick: self.current_tick,
            event,
        });
        self.write_seq = self.write_seq.wrapping_add(1);
        seq
    }

    /// Creates a new subscriber cursor positioned at the earliest event still
    /// retained in the ring buffer.
    #[must_use]
    pub fn subscribe(&self) -> GameplayEventCursor {
        GameplayEventCursor {
            next_seq: self.oldest_available_seq(),
            dropped_count: 0,
        }
    }

    /// Creates a new subscriber cursor positioned at the current head (only future events).
    #[must_use]
    pub fn subscribe_latest(&self) -> GameplayEventCursor {
        GameplayEventCursor {
            next_seq: self.write_seq,
            dropped_count: 0,
        }
    }

    /// Returns the oldest sequence number currently retained in the ring buffer.
    #[must_use]
    pub const fn oldest_available_seq(&self) -> u64 {
        self.write_seq.saturating_sub(MAX_EVENTS as u64)
    }

    /// Total number of events published since creation or last [`Self::clear`].
    #[must_use]
    pub const fn total_published(&self) -> u64 {
        self.write_seq
    }

    /// Returns how many unread events are currently available for `cursor`.
    #[must_use]
    pub fn pending_for(&self, cursor: &GameplayEventCursor) -> usize {
        let start = cursor.next_seq.max(self.oldest_available_seq());
        self.write_seq.saturating_sub(start) as usize
    }

    /// Drains all unread events for `cursor` via a zero-allocation iterator,
    /// advancing `cursor.next_seq` as events are yielded (or immediately clamping
    /// lagged cursors to the oldest retained event and recording `dropped_count`).
    pub fn drain<'a>(&'a self, cursor: &'a mut GameplayEventCursor) -> GameplayEventDrain<'a> {
        let oldest = self.oldest_available_seq();
        if cursor.next_seq < oldest {
            cursor.dropped_count += oldest - cursor.next_seq;
            cursor.next_seq = oldest;
        }
        GameplayEventDrain {
            bus: self,
            cursor,
            end_seq: self.write_seq,
        }
    }

    /// Clears all buffered events and resets sequence counters.
    pub fn clear(&mut self) {
        self.ring = [None; MAX_EVENTS];
        self.write_seq = 0;
    }
}

/// Zero-allocation iterator returned by [`GameplayEventBus::drain`].
#[derive(Debug)]
pub struct GameplayEventDrain<'a> {
    bus: &'a GameplayEventBus,
    cursor: &'a mut GameplayEventCursor,
    end_seq: u64,
}

impl Iterator for GameplayEventDrain<'_> {
    type Item = GameplayEventRecord;

    fn next(&mut self) -> Option<Self::Item> {
        while self.cursor.next_seq < self.end_seq {
            let seq = self.cursor.next_seq;
            self.cursor.next_seq += 1;
            let slot = (seq as usize) % MAX_EVENTS;
            if let Some(rec) = self.bus.ring[slot]
                && rec.seq == seq
            {
                return Some(rec);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end_seq.saturating_sub(self.cursor.next_seq) as usize;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for GameplayEventDrain<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_transitions_smoothly_and_deterministically_across_presets() {
        let mut w_a = SharedWorldWeather::from_preset(WeatherPreset::ClearCoastal);
        let mut w_b = SharedWorldWeather::from_preset(WeatherPreset::ClearCoastal);

        let storm = WeatherPreset::MonsoonStorm.state();
        let mut prev_rain = w_a.rain_intensity;

        for _ in 0..120 {
            w_a.step(1.0 / 30.0, WeatherPreset::MonsoonStorm);
            w_b.step(1.0 / 30.0, WeatherPreset::MonsoonStorm);
            assert!(w_a.rain_intensity >= prev_rain - 1e-6);
            assert!(w_a.rain_intensity <= storm.rain_intensity + 1e-5);
            prev_rain = w_a.rain_intensity;
        }

        // Exact determinism across identical step sequences.
        assert_eq!(w_a, w_b);
        // After 4 seconds at 0.5 Hz, should be strongly converged toward MonsoonStorm.
        assert!(w_a.rain_intensity > 0.75);
        assert!(w_a.puddle_wetness > 0.75);
        assert!(w_a.surf_chop > 0.75);
        assert!(w_a.wind_speed_mps() > 12.0);

        // Transition to AlpineBlizzard: temperature drops below freezing, snow rises, rain falls.
        for _ in 0..240 {
            w_a.step(1.0 / 30.0, WeatherPreset::AlpineBlizzard);
        }
        assert!(w_a.temperature_c < -8.0);
        assert!(w_a.snow_intensity > 0.85);
        assert!(w_a.rain_intensity < 0.05);

        // Shortest-arc azimuth wrap check: GoldenHour (258) -> CoastalFog (108) wraps across 180 or 360 cleanly.
        let mut w_sun = SharedWorldWeather::from_preset(WeatherPreset::GoldenHour);
        w_sun.step(1.0, WeatherPreset::CoastalFog);
        let dir = w_sun.sun_direction();
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
    }

    #[test]
    fn surface_collider_registry_assigns_physical_properties_and_weather_modulation() {
        let mut registry = SurfaceColliderRegistry::new();
        assert!(registry.is_empty());

        let all_surfaces = [
            (1, ColliderSurfaceType::DrySand),
            (2, ColliderSurfaceType::WetSand),
            (3, ColliderSurfaceType::Rock),
            (4, ColliderSurfaceType::Grass),
            (5, ColliderSurfaceType::Wood),
            (6, ColliderSurfaceType::Metal),
            (7, ColliderSurfaceType::Snow),
            (8, ColliderSurfaceType::Ice),
            (9, ColliderSurfaceType::Asphalt),
            (10, ColliderSurfaceType::ShallowWater),
        ];

        for (id, surface) in all_surfaces {
            registry.register(id, surface);
        }
        assert_eq!(registry.len(), 10);

        let ice = registry.properties(8);
        let asphalt = registry.properties(9);
        let snow = registry.properties(7);
        assert!(ice.kinetic_friction < asphalt.kinetic_friction);
        assert!(snow.penetration_depth_m > 0.05);
        assert_eq!(ice.acoustic_tag, SurfaceAcousticTag::GlacialIce);

        // Weather lowers wet asphalt friction and turns dry sand into wet sand under monsoon.
        let storm = SharedWorldWeather::from_preset(WeatherPreset::MonsoonStorm);
        let wet_asphalt = registry.properties_under_weather(9, &storm);
        assert!(wet_asphalt.kinetic_friction < asphalt.kinetic_friction);

        let rain_sand = registry.properties_under_weather(1, &storm);
        assert_eq!(rain_sand.acoustic_tag, SurfaceAcousticTag::WetSand);

        // Unknown collider falls back to Rock.
        assert_eq!(registry.surface_type(999), ColliderSurfaceType::Rock);
        assert_eq!(registry.unregister(1), Some(ColliderSurfaceType::DrySand));
    }

    #[test]
    fn gameplay_event_bus_multi_subscriber_fanout_and_ring_wrap() {
        let mut bus = GameplayEventBus::new();
        let mut audio_cursor = bus.subscribe();
        let mut vfx_cursor = bus.subscribe();
        let mut trauma_cursor = bus.subscribe();

        bus.set_tick(42);
        bus.publish(GameplayEvent::Footstep {
            entity_id: 1,
            position: [1.0, 0.0, 2.0],
            surface: ColliderSurfaceType::WetSand,
            speed_mps: 4.5,
            is_left_foot: true,
        });
        bus.publish(GameplayEvent::WaterEntry {
            entity_id: 1,
            position: [2.0, -0.2, 3.0],
            velocity: [0.0, -4.0, 1.0],
            radius_m: 0.45,
        });
        bus.publish(GameplayEvent::Parry {
            defender_id: 1,
            attacker_id: 7,
            position: [2.5, 1.2, 3.0],
            perfect: true,
        });
        bus.publish(GameplayEvent::WaterfallSplash {
            emitter_id: 9,
            position: [10.0, 0.0, -5.0],
            flow_rate: 12.0,
            radius_m: 2.5,
        });

        let audio_events: Vec<_> = bus.drain(&mut audio_cursor).collect();
        let vfx_events: Vec<_> = bus.drain(&mut vfx_cursor).collect();
        let trauma_events: Vec<_> = bus.drain(&mut trauma_cursor).collect();

        assert_eq!(audio_events.len(), 4);
        assert_eq!(audio_events, vfx_events);
        assert_eq!(vfx_events, trauma_events);
        assert_eq!(audio_events[0].tick, 42);
        assert_eq!(bus.pending_for(&audio_cursor), 0);

        // Overflow the 128-slot ring buffer with 160 more events and verify dropped_count accounting.
        for i in 0..160u64 {
            bus.set_tick(100 + i);
            bus.publish(GameplayEvent::SnowCarve {
                entity_id: i,
                position: [i as f32, 0.0, 0.0],
                velocity: [2.0, 0.0, 0.0],
                depth_m: 0.08,
                width_m: 0.25,
            });
        }

        // audio_cursor was at seq 4; write_seq is now 164; oldest retained is 36 -> 32 dropped.
        let drained: Vec<_> = bus.drain(&mut audio_cursor).collect();
        assert_eq!(drained.len(), MAX_EVENTS);
        assert_eq!(audio_cursor.dropped_count, 32);
        assert_eq!(drained.first().unwrap().seq, 36);
        assert_eq!(drained.last().unwrap().seq, 163);
    }

    #[test]
    fn solar_clock_rises_east_peaks_at_noon_sets_west() {
        let (e6, a6) = solar_angles(6.0, 36.0, 10.0);
        let (e12, a12) = solar_angles(12.0, 36.0, 10.0);
        let (e18, a18) = solar_angles(18.0, 36.0, 10.0);
        let (e0, _) = solar_angles(0.0, 36.0, 10.0);
        assert!(e12 > 60.0 && e12 < 66.0, "noon elevation {e12}");
        assert!((a12 - 180.0).abs() < 1.0, "noon azimuth {a12}");
        assert!(e6 > -5.0 && e6 < 15.0 && a6 > 60.0 && a6 < 120.0, "morning {e6} {a6}");
        assert!(e18 > -5.0 && e18 < 15.0 && a18 > 240.0 && a18 < 300.0, "evening {e18} {a18}");
        assert!(e0 < -40.0, "midnight {e0}");
    }

    #[test]
    fn rain_and_overcast_presets_transition_and_keep_the_clock() {
        let mut w = SharedWorldWeather::from_preset(WeatherPreset::ClearCoastal);
        for _ in 0..600 {
            w.step_with_clock(0.05, WeatherPreset::CoastalRain, 21.0, 36.0, 10.0);
        }
        assert!(w.rain_intensity > 0.5 && w.cloud_coverage > 0.9 && w.puddle_wetness > 0.6);
        assert!(w.sun_elevation_deg < 0.0, "21:00 is after sunset");
        assert!(!WeatherPreset::CoastalRain.has_lightning() && WeatherPreset::MonsoonStorm.has_lightning());
        let o = WeatherPreset::Overcast.state();
        assert!(o.rain_intensity == 0.0 && o.cloud_coverage > 0.8);
    }
}
