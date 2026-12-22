//! Clean-Room Celestial Sky, Day/Night Ephemeris & Procedural Starfield (`MPL-2.0`).
//!
//! Adapts Moore's RPG `DaySequence` + `CelestialVault` architecture for Foreplay:
//! - [`CelestialClock`] (day-of-year, solar time, observer latitude) producing analytical
//!   [`SunMoonEphemeris`] (elevation, azimuth, world directions, lunar phase, and [`DayPhase`]).
//! - Procedural single-scatter Rayleigh + Henyey-Greenstein Mie sky atmosphere
//!   ([`SkyAtmosphereConfig`], [`SkyPalette`], [`evaluate_sky_palette`],
//!   [`evaluate_sky_direction_color`]).
//! - Deterministic procedural starfield catalog ([`StarRecord`], [`CelestialVault`]) with
//!   Planckian spectral colors and Local Sidereal Time sky-dome rotation.
//! - Live `FeelSpecKnob` export via [`CelestialFeelSpec::to_feel_spec_knobs`].

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

/// Mean synodic lunar month in solar days.
pub const SYNODIC_MONTH_DAYS: f32 = 29.530_59;

/// Mean sidereal lunar month in solar days.
pub const SIDEREAL_MONTH_DAYS: f32 = 27.321_66;

/// Earth axial obliquity in degrees.
pub const EARTH_OBLIQUITY_DEG: f32 = 23.44;

/// Coarse lighting phase of the diurnal cycle derived from solar elevation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DayPhase {
    /// Sun below -12° (nautical/astronomical night, stars fully visible).
    Night,
    /// Sun between -12° and -4° (deep twilight).
    AstronomicalTwilight,
    /// Sun rising through [-4°, +8°].
    Dawn,
    /// Sun well above horizon (> +8°).
    Day,
    /// Sun setting through [+8°, 0°].
    GoldenHour,
    /// Sun sinking through [0°, -4°].
    Dusk,
}

/// Astronomical clock driving Foreplay's `DaySequence` and `CelestialVault`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelestialClock {
    /// Day of the solar year in `[1.0, 366.0)` (`80.0` ≈ spring equinox, `172.0` ≈ summer solstice).
    pub day_of_year: f32,
    /// Local solar time in hours `[0.0, 24.0)` (`0.0` = midnight, `12.0` = solar noon).
    pub solar_time_hours: f32,
    /// Observer latitude in degrees `[-90.0, 90.0]` (`+` North, `-` South).
    pub latitude_deg: f32,
    /// Simulation speed in solar hours per real second (`0.0` = paused).
    pub time_scale: f32,
}

impl Default for CelestialClock {
    fn default() -> Self {
        Self {
            day_of_year: 172.0,
            solar_time_hours: 10.5,
            latitude_deg: 37.77,
            time_scale: 0.0,
        }
    }
}

impl CelestialClock {
    /// Construct a new [`CelestialClock`] with clamped latitude and wrapped solar time.
    #[must_use]
    pub fn new(day_of_year: f32, solar_time_hours: f32, latitude_deg: f32) -> Self {
        let mut clock = Self {
            day_of_year: 1.0 + (day_of_year - 1.0).rem_euclid(365.0),
            solar_time_hours: solar_time_hours.rem_euclid(24.0),
            latitude_deg: latitude_deg.clamp(-89.9, 89.9),
            time_scale: 0.0,
        };
        if !clock.day_of_year.is_finite() {
            clock.day_of_year = 80.0;
        }
        if !clock.solar_time_hours.is_finite() {
            clock.solar_time_hours = 12.0;
        }
        clock
    }

    /// Advance the clock by `delta_hours`, wrapping hours into `[0, 24)` and rolling days over.
    pub fn advance_hours(&mut self, delta_hours: f32) {
        let total = self.solar_time_hours + delta_hours;
        let day_delta = total.div_euclid(24.0);
        self.solar_time_hours = total.rem_euclid(24.0);
        self.day_of_year = 1.0 + (self.day_of_year - 1.0 + day_delta).rem_euclid(365.0);
    }

    /// Advance the clock by `delta_seconds` scaled by `self.time_scale`.
    pub fn advance_seconds(&mut self, delta_seconds: f32) {
        self.advance_hours(delta_seconds * self.time_scale);
    }

    /// Normalized progress through the 24-hour solar day in `[0.0, 1.0)`.
    #[must_use]
    pub fn normalized_day_progress(&self) -> f32 {
        self.solar_time_hours.rem_euclid(24.0) / 24.0
    }

    /// Approximate Local Sidereal Time in radians `[0, 2π)` for rotating the star vault.
    #[must_use]
    pub fn local_sidereal_angle_rad(&self) -> f32 {
        let year_frac = (self.day_of_year - 80.0) / 365.25;
        let day_frac = self.solar_time_hours / 24.0;
        ((year_frac + day_frac).rem_euclid(1.0)) * TAU
    }

    /// Compute analytical sun and moon ephemeris for the current clock instant.
    #[must_use]
    pub fn ephemeris(&self) -> SunMoonEphemeris {
        let lat = self.latitude_deg.clamp(-89.9, 89.9).to_radians();
        let solar_hour_angle = ((self.solar_time_hours - 12.0) * 15.0).to_radians();

        // Solar declination (Spencer / Cooper analytical approximation)
        let decl_sun =
            EARTH_OBLIQUITY_DEG.to_radians() * ((TAU / 365.0) * (self.day_of_year - 81.0)).sin();

        let (sun_elevation_rad, sun_azimuth_rad) =
            equatorial_to_horizontal(lat, decl_sun, solar_hour_angle);
        let sun_direction = horizontal_to_world_dir(sun_elevation_rad, sun_azimuth_rad);

        // Lunar synodic phase [0, 1): 0.0 = new moon, 0.5 = full moon
        let continuous_days = self.day_of_year + self.solar_time_hours / 24.0;
        let lunar_phase = (continuous_days / SYNODIC_MONTH_DAYS).rem_euclid(1.0);
        let moon_illumination = 0.5 * (1.0 - (lunar_phase * TAU).cos());

        // Lunar hour angle lags solar hour angle by synodic phase
        let moon_hour_angle = wrap_signed_pi(solar_hour_angle - lunar_phase * TAU);
        // Lunar declination oscillates with sidereal month + 5.14° orbital inclination
        let decl_moon = (EARTH_OBLIQUITY_DEG + 5.14).to_radians()
            * ((TAU / SIDEREAL_MONTH_DAYS) * continuous_days).sin();

        let (moon_elevation_rad, moon_azimuth_rad) =
            equatorial_to_horizontal(lat, decl_moon, moon_hour_angle);
        let moon_direction = horizontal_to_world_dir(moon_elevation_rad, moon_azimuth_rad);

        let sun_elev_deg = sun_elevation_rad.to_degrees();
        let is_morning = self.solar_time_hours < 12.0;
        let day_phase = if sun_elev_deg < -12.0 {
            DayPhase::Night
        } else if sun_elev_deg < -4.0 {
            DayPhase::AstronomicalTwilight
        } else if sun_elev_deg <= 8.0 {
            if is_morning {
                DayPhase::Dawn
            } else if sun_elev_deg >= 0.0 {
                DayPhase::GoldenHour
            } else {
                DayPhase::Dusk
            }
        } else {
            DayPhase::Day
        };

        // Smooth daylight factor from -6° (civil twilight) to +12° (full daylight)
        let daylight_factor = smoothstep(-6.0, 12.0, sun_elev_deg);

        SunMoonEphemeris {
            sun_elevation_rad,
            sun_azimuth_rad,
            sun_direction,
            moon_elevation_rad,
            moon_azimuth_rad,
            moon_direction,
            lunar_phase,
            moon_illumination,
            day_phase,
            daylight_factor,
        }
    }
}

/// Analytical sun & moon position, lunar phase, and diurnal state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunMoonEphemeris {
    /// Solar altitude above horizon in radians (`-π/2..=π/2`).
    pub sun_elevation_rad: f32,
    /// Solar azimuth in radians clockwise from North (`0 = N, π/2 = E, π = S, 3π/2 = W`).
    pub sun_azimuth_rad: f32,
    /// Unit vector pointing toward the sun in right-handed world space (`+Y` up, `+X` east, `-Z` north).
    pub sun_direction: Vec3,
    /// Lunar altitude above horizon in radians.
    pub moon_elevation_rad: f32,
    /// Lunar azimuth in radians clockwise from North.
    pub moon_azimuth_rad: f32,
    /// Unit vector pointing toward the moon in world space.
    pub moon_direction: Vec3,
    /// Synodic lunar phase in `[0.0, 1.0)` (`0.0` = new moon, `0.5` = full moon).
    pub lunar_phase: f32,
    /// Illuminated lunar disc fraction in `[0.0, 1.0]`.
    pub moon_illumination: f32,
    /// Classified diurnal lighting phase.
    pub day_phase: DayPhase,
    /// Smooth daylight weight in `[0.0, 1.0]` (`0.0` = deep night, `1.0` = full day).
    pub daylight_factor: f32,
}

/// Convert equatorial `(latitude, declination, hour_angle)` to horizontal `(elevation, azimuth)`.
fn equatorial_to_horizontal(lat: f32, decl: f32, hour_angle: f32) -> (f32, f32) {
    let sin_alt =
        (lat.sin() * decl.sin() + lat.cos() * decl.cos() * hour_angle.cos()).clamp(-1.0, 1.0);
    let elev = sin_alt.asin();
    let denom = (lat.cos() * elev.cos()).max(1e-5);
    let cos_az = ((decl.sin() - lat.sin() * sin_alt) / denom).clamp(-1.0, 1.0);
    let mut az = cos_az.acos();
    if hour_angle > 0.0 {
        az = TAU - az;
    }
    (elev, az.rem_euclid(TAU))
}

/// Convert `(elevation, azimuth)` to right-handed world direction (`+Y` up, `+X` east, `-Z` north).
fn horizontal_to_world_dir(elev: f32, az: f32) -> Vec3 {
    let cos_e = elev.cos();
    Vec3::new(cos_e * az.sin(), elev.sin(), -cos_e * az.cos()).normalize_or_zero()
}

fn wrap_signed_pi(angle: f32) -> f32 {
    let mut a = (angle + PI).rem_euclid(TAU) - PI;
    if a <= -PI {
        a += TAU;
    }
    a
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ============================================================================
// Procedural Rayleigh / Mie Sky Atmosphere
// ============================================================================

/// Physical Rayleigh + Mie atmospheric scattering parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyAtmosphereConfig {
    /// RGB Rayleigh scattering coefficients (wavelength-dependent `λ^-4`, blue > green > red).
    pub rayleigh_scattering: Vec3,
    /// Mie aerosol scattering coefficient.
    pub mie_scattering: f32,
    /// Henyey-Greenstein Mie forward scattering asymmetry `g` in `[0.0, 0.99]`.
    pub mie_g: f32,
    /// Atmospheric turbidity / haze multiplier (`1.0` = crystal clear, `10.0` = hazy).
    pub turbidity: f32,
    /// Sky exposure multiplier.
    pub exposure: f32,
}

impl Default for SkyAtmosphereConfig {
    fn default() -> Self {
        Self {
            rayleigh_scattering: Vec3::new(0.18, 0.42, 1.0),
            mie_scattering: 0.08,
            mie_g: 0.76,
            turbidity: 2.2,
            exposure: 1.0,
        }
    }
}

/// Evaluated procedural sky lighting palette for a given [`SunMoonEphemeris`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyPalette {
    /// Linear RGB sky color at the zenith (`+Y`).
    pub zenith_color: Vec3,
    /// Linear RGB sky color at the horizon (`y ≈ 0`).
    pub horizon_color: Vec3,
    /// Linear RGB direct solar disc & directional light tint.
    pub sun_color: Vec3,
    /// Linear RGB lunar directional light tint.
    pub moon_color: Vec3,
    /// Linear RGB hemisphere ambient fill color.
    pub ambient_color: Vec3,
    /// Procedural starfield visibility multiplier in `[0.0, 1.0]`.
    pub star_visibility: f32,
    /// Effective directional sun light energy.
    pub sun_intensity: f32,
    /// Effective directional moon light energy.
    pub moon_intensity: f32,
}

/// Henyey-Greenstein phase function for Mie aerosol forward scattering.
#[must_use]
pub fn mie_phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g_clamped = g.clamp(-0.95, 0.95);
    let g2 = g_clamped * g_clamped;
    let denom = (1.0 + g2 - 2.0 * g_clamped * cos_theta).max(1e-4);
    (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
}

/// Rayleigh molecular scattering phase function.
#[must_use]
pub fn rayleigh_phase(cos_theta: f32) -> f32 {
    (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta)
}

/// Evaluate Rayleigh/Mie zenith, horizon, sun, moon, and ambient colors for `ephemeris`.
#[must_use]
pub fn evaluate_sky_palette(
    ephemeris: &SunMoonEphemeris,
    config: &SkyAtmosphereConfig,
) -> SkyPalette {
    let sun_sin = ephemeris.sun_elevation_rad.sin();
    let sun_elev_deg = ephemeris.sun_elevation_rad.to_degrees();
    let turbidity = config.turbidity.clamp(1.0, 10.0);
    let exposure = config.exposure.max(0.05);

    // Kasten-Young optical air mass approximation for solar transmittance
    let air_mass = if sun_sin > 0.0 {
        1.0 / (sun_sin + 0.15 * (sun_elev_deg + 3.885).max(0.1).powf(-1.253))
    } else {
        38.0
    };

    // Beer-Lambert wavelength-selective extinction (red transmits farthest at low sun!)
    let beta_r = config.rayleigh_scattering * 0.28;
    let beta_m = Vec3::splat(config.mie_scattering * turbidity * 0.35);
    let optical_depth = (beta_r + beta_m) * air_mass.min(18.0);
    let sun_transmittance = Vec3::new(
        (-optical_depth.x).exp(),
        (-optical_depth.y).exp(),
        (-optical_depth.z).exp(),
    );

    let day = ephemeris.daylight_factor;
    let twilight_band =
        smoothstep(-10.0, 0.0, sun_elev_deg) * (1.0 - smoothstep(2.0, 18.0, sun_elev_deg));

    // Zenith color: deep night navy -> Rayleigh blue daylight
    let night_zenith = Vec3::new(0.008, 0.012, 0.028)
        + Vec3::new(0.012, 0.018, 0.032)
            * ephemeris.moon_illumination
            * smoothstep(-2.0, 20.0, ephemeris.moon_elevation_rad.to_degrees());
    let day_zenith = (config.rayleigh_scattering * Vec3::new(0.45, 0.65, 0.95) * exposure)
        .clamp(Vec3::ZERO, Vec3::splat(2.0));
    let zenith_color = night_zenith.lerp(day_zenith, day);

    // Horizon color: pale Rayleigh+Mie haze at noon, rich amber/crimson at dawn/dusk
    let night_horizon = Vec3::new(0.015, 0.022, 0.045)
        + Vec3::new(0.018, 0.024, 0.038)
            * ephemeris.moon_illumination
            * smoothstep(-2.0, 15.0, ephemeris.moon_elevation_rad.to_degrees());
    let day_horizon =
        (Vec3::new(0.55, 0.70, 0.88) + Vec3::splat(0.04 * (turbidity - 1.0))) * exposure;
    let sunset_glow = Vec3::new(0.95, 0.42, 0.16) * (0.65 + 0.1 * turbidity) * exposure;
    let horizon_color = night_horizon
        .lerp(day_horizon, day)
        .lerp(sunset_glow, twilight_band * 0.85);

    let sun_intensity = smoothstep(-2.0, 12.0, sun_elev_deg) * 1.4 * exposure;
    let sun_color =
        (sun_transmittance * Vec3::new(1.0, 0.96, 0.90) * exposure).max(Vec3::new(0.0, 0.0, 0.0));

    let moon_vis = smoothstep(-2.0, 10.0, ephemeris.moon_elevation_rad.to_degrees());
    let moon_intensity = moon_vis * (0.04 + 0.22 * ephemeris.moon_illumination) * exposure;
    let moon_color = Vec3::new(0.68, 0.78, 0.96);

    let ambient_color = zenith_color * 0.45 + horizon_color * 0.55;
    let star_visibility = (1.0 - smoothstep(-10.0, -1.0, sun_elev_deg)).clamp(0.0, 1.0);

    SkyPalette {
        zenith_color,
        horizon_color,
        sun_color,
        moon_color,
        ambient_color,
        star_visibility,
        sun_intensity,
        moon_intensity,
    }
}

/// Evaluate procedural Rayleigh + Mie sky radiance along an arbitrary view ray direction.
#[must_use]
pub fn evaluate_sky_direction_color(
    view_dir: Vec3,
    ephemeris: &SunMoonEphemeris,
    config: &SkyAtmosphereConfig,
) -> Vec3 {
    let dir = view_dir.normalize_or_zero();
    let palette = evaluate_sky_palette(ephemeris, config);

    let up_t = dir.y.clamp(0.0, 1.0).powf(0.55);
    let base_sky = palette.horizon_color.lerp(palette.zenith_color, up_t);

    // Add Rayleigh + Mie solar aureole when sun is near or above horizon
    let cos_sun = dir.dot(ephemeris.sun_direction).clamp(-1.0, 1.0);
    let r_phase = rayleigh_phase(cos_sun);
    let m_phase = mie_phase_hg(cos_sun, config.mie_g).min(6.0);
    let sun_scatter = palette.sun_color
        * palette.sun_intensity
        * (config.rayleigh_scattering * r_phase * 0.35
            + Vec3::splat(config.mie_scattering * m_phase * 0.45));

    // Subtle lunar aureole at night
    let cos_moon = dir.dot(ephemeris.moon_direction).clamp(-1.0, 1.0);
    let moon_halo =
        palette.moon_color * palette.moon_intensity * mie_phase_hg(cos_moon, 0.82).min(4.0) * 0.08;

    (base_sky + sun_scatter + moon_halo).max(Vec3::ZERO)
}

// ============================================================================
// Deterministic Procedural Starfield Catalog (`StarRecord`, `CelestialVault`)
// ============================================================================

/// A single star in the deterministic procedural [`CelestialVault`] catalog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarRecord {
    /// Deterministic star catalog ID.
    pub id: u32,
    /// Unit direction on the J2000-style equatorial celestial sphere.
    pub direction: Vec3,
    /// Apparent visual magnitude (`-1.4` brightest to `6.0` naked-eye limit).
    pub magnitude: f32,
    /// Linear RGB Planckian blackbody star color.
    pub color_rgb: [f32; 3],
    /// Effective photospheric temperature in Kelvin (`2800K..=28000K`).
    pub spectral_temp_k: f32,
}

impl StarRecord {
    /// Relative linear luminous flux derived from apparent magnitude (Pogson's ratio `10^(-0.4 m)`).
    #[must_use]
    pub fn relative_brightness(&self) -> f32 {
        10.0_f32
            .powf(-0.4 * (self.magnitude - 1.0))
            .clamp(0.005, 10.0)
    }
}

/// Deterministic procedural starfield vault with sidereal sky-dome rotation.
#[derive(Clone, Debug, PartialEq)]
pub struct CelestialVault {
    pub seed: u64,
    pub stars: Vec<StarRecord>,
}

impl CelestialVault {
    /// Deterministically generate `count` stars distributed uniformly on the celestial sphere.
    #[must_use]
    pub fn generate(seed: u64, count: usize) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut stars = Vec::with_capacity(count);

        for i in 0..count {
            // Uniform sphere sampling: z in [-1, 1], phi in [0, 2π)
            let u1 = rng.next_f32();
            let u2 = rng.next_f32();
            let z = 2.0 * u1 - 1.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = u2 * TAU;
            let direction = Vec3::new(r * phi.cos(), z, r * phi.sin()).normalize_or_zero();

            // Realistic power-law magnitude distribution: many faint stars, few bright stars
            let u_mag = rng.next_f32().clamp(1e-4, 1.0);
            let magnitude = -1.2 + 7.2 * u_mag.powf(0.32);

            // Spectral temperature distribution (mostly F/G/K, rarer O/B blue giants and M dwarfs)
            let u_temp = rng.next_f32();
            let spectral_temp_k = if u_temp < 0.12 {
                12_000.0 + rng.next_f32() * 16_000.0
            } else if u_temp < 0.72 {
                4_500.0 + rng.next_f32() * 4_500.0
            } else {
                2_800.0 + rng.next_f32() * 1_700.0
            };

            let color_rgb = kelvin_to_linear_rgb(spectral_temp_k);

            stars.push(StarRecord {
                id: i as u32,
                direction,
                magnitude,
                color_rgb,
                spectral_temp_k,
            });
        }

        Self { seed, stars }
    }

    /// Rotate the equatorial star catalog into the observer's horizon frame for `clock`,
    /// returning `(world_direction, &StarRecord)` for all stars above `min_elevation_rad`.
    #[must_use]
    pub fn visible_stars_at(
        &self,
        clock: &CelestialClock,
        min_elevation_rad: f32,
    ) -> Vec<(Vec3, &StarRecord)> {
        let lst = clock.local_sidereal_angle_rad();
        let co_lat = FRAC_PI_2 - clock.latitude_deg.clamp(-89.9, 89.9).to_radians();
        let (sin_lst, cos_lst) = lst.sin_cos();
        let (sin_cl, cos_cl) = co_lat.sin_cos();
        let min_y = min_elevation_rad.sin();

        let mut visible = Vec::new();
        for star in &self.stars {
            // Rotate around celestial pole (+Y) by Local Sidereal Time
            let x1 = star.direction.x * cos_lst - star.direction.z * sin_lst;
            let y1 = star.direction.y;
            let z1 = star.direction.x * sin_lst + star.direction.z * cos_lst;

            // Tilt pole by observer co-latitude around East-West (+X) axis
            let world_y = y1 * cos_cl - z1 * sin_cl;
            if world_y >= min_y {
                let world_z = y1 * sin_cl + z1 * cos_cl;
                let dir = Vec3::new(x1, world_y, world_z).normalize_or_zero();
                visible.push((dir, star));
            }
        }
        visible
    }
}

/// Deterministic SplitMix64 PRNG (zero external RNG dependencies, cross-platform identical).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Approximate Planckian blackbody tint in linear RGB for a star temperature in Kelvin.
#[must_use]
pub fn kelvin_to_linear_rgb(kelvin: f32) -> [f32; 3] {
    let t = (kelvin.clamp(2_000.0, 30_000.0)) / 100.0;
    let r = if t <= 66.0 {
        1.0
    } else {
        (1.292_936_2 * (t - 60.0).powf(-0.133_204_76)).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        (0.390_081_58 * t.ln() - 0.631_841_4).clamp(0.0, 1.0)
    } else {
        (1.129_890_9 * (t - 60.0).powf(-0.075_514_85)).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        (0.543_206_8 * (t - 10.0).ln() - 1.196_254_1).clamp(0.0, 1.0)
    };
    [r, g, b]
}

// ============================================================================
// Live `CelestialFeelSpec` (`FeelSpecKnob` Export)
// ============================================================================

/// High-level authorable sky & day-sequence feel specification for live editor sliders.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelestialFeelSpec {
    /// Local solar time in hours (`0.0..=24.0`).
    pub solar_time_hours: f32,
    /// Day of the year (`1.0..=365.0`).
    pub day_of_year: f32,
    /// Observer latitude in degrees (`-85.0..=85.0`).
    pub latitude_deg: f32,
    /// Atmospheric turbidity (`1.0..=10.0`).
    pub turbidity: f32,
    /// Rayleigh scattering intensity scale (`0.2..=2.5`).
    pub rayleigh_scale: f32,
    /// Mie forward-scattering anisotropy `g` (`0.0..=0.95`).
    pub mie_anisotropy: f32,
    /// Nighttime starfield brightness multiplier (`0.0..=3.0`).
    pub star_brightness: f32,
}

impl Default for CelestialFeelSpec {
    fn default() -> Self {
        Self {
            solar_time_hours: 10.5,
            day_of_year: 172.0,
            latitude_deg: 37.77,
            turbidity: 2.2,
            rayleigh_scale: 1.0,
            mie_anisotropy: 0.76,
            star_brightness: 1.0,
        }
    }
}

impl CelestialFeelSpec {
    /// Export all 7 live celestial sky parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "celestial.solar_time_hours".to_owned(),
                intent: "Local solar time of day driving sun/moon arc and sky lighting".to_owned(),
                unit: "hr".to_owned(),
                min: 0.0,
                max: 24.0,
                default_value: f64::from(self.solar_time_hours),
            },
            FeelSpecKnob {
                key: "celestial.day_of_year".to_owned(),
                intent:
                    "Calendar day of year controlling seasonal solar declination and lunar phase"
                        .to_owned(),
                unit: "day".to_owned(),
                min: 1.0,
                max: 365.0,
                default_value: f64::from(self.day_of_year),
            },
            FeelSpecKnob {
                key: "celestial.latitude_deg".to_owned(),
                intent:
                    "Observer geographic latitude shaping solar zenith angle and star vault tilt"
                        .to_owned(),
                unit: "deg".to_owned(),
                min: -85.0,
                max: 85.0,
                default_value: f64::from(self.latitude_deg),
            },
            FeelSpecKnob {
                key: "celestial.turbidity".to_owned(),
                intent:
                    "Atmospheric aerosol haze turbidity controlling horizon glow and extinction"
                        .to_owned(),
                unit: "ratio".to_owned(),
                min: 1.0,
                max: 10.0,
                default_value: f64::from(self.turbidity),
            },
            FeelSpecKnob {
                key: "celestial.rayleigh_scale".to_owned(),
                intent: "Rayleigh molecular scattering strength controlling zenith sky blueness"
                    .to_owned(),
                unit: "x".to_owned(),
                min: 0.2,
                max: 2.5,
                default_value: f64::from(self.rayleigh_scale),
            },
            FeelSpecKnob {
                key: "celestial.mie_anisotropy".to_owned(),
                intent: "Henyey-Greenstein Mie forward scattering anisotropy for solar aureole"
                    .to_owned(),
                unit: "g".to_owned(),
                min: 0.0,
                max: 0.95,
                default_value: f64::from(self.mie_anisotropy),
            },
            FeelSpecKnob {
                key: "celestial.star_brightness".to_owned(),
                intent: "Nighttime procedural starfield luminance multiplier".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 3.0,
                default_value: f64::from(self.star_brightness),
            },
        ]
    }

    /// Build a [`CelestialClock`] from this feel spec.
    #[must_use]
    pub fn to_clock(&self) -> CelestialClock {
        CelestialClock::new(self.day_of_year, self.solar_time_hours, self.latitude_deg)
    }

    /// Build a [`SkyAtmosphereConfig`] from this feel spec.
    #[must_use]
    pub fn to_atmosphere_config(&self) -> SkyAtmosphereConfig {
        let base = SkyAtmosphereConfig::default();
        SkyAtmosphereConfig {
            rayleigh_scattering: base.rayleigh_scattering * self.rayleigh_scale.clamp(0.2, 2.5),
            mie_scattering: base.mie_scattering,
            mie_g: self.mie_anisotropy.clamp(0.0, 0.95),
            turbidity: self.turbidity.clamp(1.0, 10.0),
            exposure: base.exposure,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ephemeris_day_night_transitions_and_solar_arc() {
        // Spring equinox (day 81) at equator (lat 0): sunrise ~6:00, zenith at 12:00, sunset ~18:00, nadir at 0:00
        let midnight = CelestialClock::new(81.0, 0.0, 0.0).ephemeris();
        let dawn = CelestialClock::new(81.0, 6.1, 0.0).ephemeris();
        let noon = CelestialClock::new(81.0, 12.0, 0.0).ephemeris();
        let sunset = CelestialClock::new(81.0, 17.9, 0.0).ephemeris();

        assert_eq!(midnight.day_phase, DayPhase::Night);
        assert!(midnight.sun_elevation_rad < -1.0);
        assert!(midnight.daylight_factor < 0.01);

        assert_eq!(dawn.day_phase, DayPhase::Dawn);
        assert!(
            dawn.sun_direction.x > 0.8,
            "dawn sun should rise in the East (+X)"
        );

        assert_eq!(noon.day_phase, DayPhase::Day);
        assert!(
            noon.sun_elevation_rad > 1.5,
            "equinox noon at equator should be near zenith"
        );
        assert!((noon.daylight_factor - 1.0).abs() < 1e-4);

        assert_eq!(sunset.day_phase, DayPhase::GoldenHour);
        assert!(
            sunset.sun_direction.x < -0.8,
            "sunset sun should set in the West (-X)"
        );
    }

    #[test]
    fn sky_palette_transitions_noon_golden_hour_and_night() {
        let cfg = SkyAtmosphereConfig::default();
        let noon_eph = CelestialClock::new(172.0, 12.0, 37.77).ephemeris();
        let golden_eph = CelestialClock::new(172.0, 19.3, 37.77).ephemeris();
        let night_eph = CelestialClock::new(172.0, 0.5, 37.77).ephemeris();

        let noon_sky = evaluate_sky_palette(&noon_eph, &cfg);
        let golden_sky = evaluate_sky_palette(&golden_eph, &cfg);
        let night_sky = evaluate_sky_palette(&night_eph, &cfg);

        // Noon zenith should be strongly Rayleigh-blue (B > R) and stars invisible
        assert!(noon_sky.zenith_color.z > noon_sky.zenith_color.x * 1.5);
        assert!(noon_sky.star_visibility < 0.01);
        assert!(noon_sky.sun_intensity > 1.0);

        // Night zenith should be dark and stars fully visible
        assert!(night_sky.zenith_color.length() < noon_sky.zenith_color.length() * 0.25);
        assert!(night_sky.star_visibility > 0.95);
        assert!(night_sky.sun_intensity < 0.01);

        // Golden hour horizon should have warmer red/blue ratio than noon horizon
        let golden_warmth = golden_sky.horizon_color.x / golden_sky.horizon_color.z.max(1e-4);
        let noon_warmth = noon_sky.horizon_color.x / noon_sky.horizon_color.z.max(1e-4);
        assert!(
            golden_warmth > noon_warmth,
            "golden hour horizon should be warmer than noon: golden={golden_warmth}, noon={noon_warmth}"
        );

        // Directional sky evaluation looking toward sun should be brighter than anti-solar azimuth at same elevation
        let s = noon_eph.sun_direction;
        let anti_solar_same_elev = Vec3::new(-s.x, s.y, -s.z).normalize_or_zero();
        let toward_sun = evaluate_sky_direction_color(s, &noon_eph, &cfg);
        let away_sun = evaluate_sky_direction_color(anti_solar_same_elev, &noon_eph, &cfg);
        assert!(toward_sun.length() > away_sun.length());
    }

    #[test]
    fn celestial_vault_is_deterministic_and_rotates_with_clock() {
        let vault_a = CelestialVault::generate(0xF02E_91A7, 512);
        let vault_b = CelestialVault::generate(0xF02E_91A7, 512);
        assert_eq!(vault_a, vault_b);
        assert_eq!(vault_a.stars.len(), 512);

        for s in &vault_a.stars {
            assert!((s.direction.length() - 1.0).abs() < 1e-4);
            assert!(s.relative_brightness() > 0.0);
        }

        let clock1 = CelestialClock::new(100.0, 22.0, 40.0);
        let mut clock2 = clock1;
        clock2.advance_hours(4.0);

        let vis1 = vault_a.visible_stars_at(&clock1, 0.0);
        let vis2 = vault_a.visible_stars_at(&clock2, 0.0);
        assert!(!vis1.is_empty());
        assert!(!vis2.is_empty());
        // Sky dome must have rotated between 22:00 and 02:00
        assert_ne!(vis1[0].0, vis2[0].0);
    }

    #[test]
    fn celestial_feel_spec_knobs_and_builders() {
        let spec = CelestialFeelSpec::default();
        let knobs = spec.to_feel_spec_knobs();
        assert_eq!(knobs.len(), 7);
        assert!(knobs.iter().all(|k| k.key.starts_with("celestial.")));
        assert!(knobs.iter().all(|k| k.min < k.max));

        let clock = spec.to_clock();
        assert!((clock.solar_time_hours - spec.solar_time_hours).abs() < 1e-5);
        let atmo = spec.to_atmosphere_config();
        assert!((atmo.turbidity - spec.turbidity).abs() < 1e-5);
    }
}
