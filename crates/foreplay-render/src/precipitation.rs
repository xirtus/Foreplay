// SPDX-License-Identifier: MPL-2.0
//! Live shared GPU precipitation pass.
//!
//! This is the renderer's precipitation owner. It consumes a small weather
//! snapshot and submits two depth-tested instanced draws against an existing
//! colour + depth target: one for snow and one for rain. There are no CPU
//! particle arrays: particle identity is the instance index and all motion,
//! size, habit and rotation values are deterministic hashes of that id.
//!
//! Snow uses an unaligned, camera-facing quad whose shape is a procedural
//! sixfold SDF. The projected diameter selects a soft subpixel splat, a
//! six-lobe plate/star, a branched dendrite, or the hero detail tier. Each
//! shape has a fixed optical-area target so the LOD transition preserves
//! coverage. Rain uses a sampled drop-size distribution, the Atlas/Gunn–Kinzer
//! terminal-speed curve, velocity-aligned quads and a shutter-derived streak.
//!
//! `atmosphere::PrecipitationParams` remains the older weather-state schema
//! used by the atmosphere validation shader; it is not the live renderer.

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Largest allowed snow capacity (one instance per flake).
pub const MAX_SNOW_PARTICLES: u32 = 80_000;
/// Largest allowed rain capacity (one instance per drop).
pub const MAX_RAIN_PARTICLES: u32 = 60_000;
/// Sampled crystal/aggregate diameter range. This replaces the old 35 mm
/// ribbon width, which was 3–30× larger than any physical snowflake.
pub const SNOW_MIN_DIAMETER_M: f32 = 0.0006;
pub const SNOW_MAX_DIAMETER_M: f32 = 0.012;
/// Screen-space diameter thresholds for snow silhouette LOD.
pub const SNOW_STAR_MIN_PX: f32 = 1.25;
pub const SNOW_BRANCH_MIN_PX: f32 = 3.0;
pub const SNOW_HERO_MIN_PX: f32 = 10.0;
/// The subpixel quad is inflated to this diameter and its alpha is reduced by
/// the area ratio, so flakes stay visible without 35 mm ribbons or popping.
pub const SNOW_SUBPIXEL_QUAD_PX: f32 = 1.25;
/// Dark target area that every snow LOD is normalised toward.
pub const SNOW_COVERAGE_TARGET: f32 = 0.23;
pub const SNOW_SPLAT_ENERGY_FACTOR: f32 = 0.977;
/// Rain uses a truncated Marshall–Palmer-like exponential size sample.
pub const RAIN_MIN_DIAMETER_MM: f32 = 0.5;
pub const RAIN_MAX_DIAMETER_MM: f32 = 5.0;
pub const RAIN_SIZE_LAMBDA_PER_MM: f32 = 2.2;
/// Near-drop liquid-lens LOD: a soft lens fades in from 3 px and reaches the
/// full/oblate hero form at 6 px. Its motion gate closes by 1.25 diameters of
/// smear, which keeps the ordinary 1/48 s gameplay path on the streak tier.
pub const RAIN_LENS_MIN_DIAMETER_PX: f32 = 3.0;
pub const RAIN_LENS_FULL_DIAMETER_PX: f32 = 6.0;
pub const RAIN_LENS_MAX_SMEAR_DIAMETERS: f32 = 1.25;
/// A presentation-only near-lens partition of the same deterministic rain
/// ids. It is not an extra weather/collision population.
pub const MAX_RAIN_LENS_CANDIDATES: u32 = 1024;

const SALT_SIZE: u32 = 0x11;
const SALT_HABIT: u32 = 0x23;
const SALT_BASE_X: u32 = 0x35;
const SALT_BASE_Y: u32 = 0x47;
const SALT_BASE_Z: u32 = 0x59;
const SALT_NEAR_OFFSET: u32 = 0x1000;
const SALT_SPEED: u32 = 0x7d;
const SALT_FLUTTER_AMP: u32 = 0x8f;
const SALT_FLUTTER_FREQ: u32 = 0xa1;
const SALT_PHASE: u32 = 0xb3;
const SALT_ROT: u32 = 0xc5;
const SALT_SPIN: u32 = 0xd7;
const SALT_RAIN_U: u32 = 0x101;
const SALT_RAIN_SPEED: u32 = 0x113;
const SALT_RAIN_BASE_X: u32 = 0x125;
const SALT_RAIN_BASE_Y: u32 = 0x137;
const SALT_RAIN_BASE_Z: u32 = 0x149;
const SALT_RAIN_LENS_X: u32 = 0x203;
const SALT_RAIN_LENS_Y: u32 = 0x205;
const SALT_RAIN_LENS_Z: u32 = 0x211;

const TAU: f32 = std::f32::consts::TAU;

#[inline]
fn finite_clamp(value: f32, low: f32, high: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(low, high)
    } else {
        fallback
    }
}

/// Snow crystal/aggregate visual family. The vertex shader samples this per
/// particle id, so every frame gets the same family and detail seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SnowHabit {
    Plate,
    Dendrite,
    Needle,
    Aggregate,
}

impl SnowHabit {
    /// Integer code used by the WGSL SDF dispatch (0..=3).
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::Plate => 0,
            Self::Dendrite => 1,
            Self::Needle => 2,
            Self::Aggregate => 3,
        }
    }

    #[must_use]
    pub const fn from_id(id: u32) -> Self {
        match id {
            0 => Self::Plate,
            1 => Self::Dendrite,
            2 => Self::Needle,
            _ => Self::Aggregate,
        }
    }
}

/// LOD class selected by projected snowflake diameter in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnowPixelClass {
    /// `< 1.25 px`: soft area-normalised splat.
    Splat,
    /// `1.25..3 px`: six-lobe star or habit-specific low-detail shape.
    Star,
    /// `3..10 px`: folded branching dendrite or habit-specific mid detail.
    Branch,
    /// `>= 10 px`: hero-tier detail.
    Hero,
}

/// Complete turn-key precipitation settings. Both kinds can be active at once;
/// counts are derived from capacity × intensity, so transitions are bounded and
/// deterministic. All values are sanitised on use.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecipitationWeather {
    /// Normalized snow intensity in `[0, 1]`.
    pub snow_intensity: f32,
    /// Normalized rain intensity in `[0, 1]`.
    pub rain_intensity: f32,
    /// Shared wind advection in metres per second.
    pub wind_mps: [f32; 3],
    /// Snow wrap extent around the camera, in metres.
    pub snow_extent_m: f32,
    /// Rain wrap extent around the camera, in metres.
    pub rain_extent_m: f32,
    /// Small camera-centred near shell for resolved snow shapes, in metres.
    pub snow_near_extent_m: f32,
    /// Fraction of active snow inside the near shell, in `[0, 1]`.
    pub snow_near_fraction: f32,
    /// Explicit rain exposure (seconds). Streak length is speed × this value.
    pub shutter_s: f32,
    /// Capacity at snow intensity 1.
    pub max_snow_particles: u32,
    /// Capacity at rain intensity 1.
    pub max_rain_particles: u32,
}

impl Default for PrecipitationWeather {
    fn default() -> Self {
        Self {
            snow_intensity: 0.0,
            rain_intensity: 0.0,
            wind_mps: [0.0; 3],
            snow_extent_m: 32.0,
            rain_extent_m: 36.0,
            snow_near_extent_m: 5.0,
            snow_near_fraction: 0.08,
            shutter_s: 1.0 / 48.0,
            max_snow_particles: 72_000,
            max_rain_particles: 48_000,
        }
    }
}

impl PrecipitationWeather {
    /// Snow at `intensity` and no rain, with default capacities.
    #[must_use]
    pub fn snow(intensity: f32) -> Self {
        Self {
            snow_intensity: intensity,
            ..Self::default()
        }
    }

    /// Rain at `intensity` and no snow, with default capacities.
    #[must_use]
    pub fn rain(intensity: f32) -> Self {
        Self {
            rain_intensity: intensity,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.snow_intensity = finite_clamp(self.snow_intensity, 0.0, 1.0, 0.0);
        self.rain_intensity = finite_clamp(self.rain_intensity, 0.0, 1.0, 0.0);
        self.wind_mps = self.wind_mps.map(|v| finite_clamp(v, -60.0, 60.0, 0.0));
        self.snow_extent_m = finite_clamp(self.snow_extent_m, 4.0, 128.0, 32.0);
        self.rain_extent_m = finite_clamp(self.rain_extent_m, 4.0, 128.0, 36.0);
        self.snow_near_extent_m = finite_clamp(self.snow_near_extent_m, 1.0, 16.0, 5.0);
        self.snow_near_fraction = finite_clamp(self.snow_near_fraction, 0.0, 1.0, 0.0);
        // High-shutter stills are the only regime where a resolved rain lens
        // is allowed (see the raindrop study's 1/2000 s gate). The default
        // weather remains 1/48 s and keeps the ordinary streak tier.
        self.shutter_s = finite_clamp(self.shutter_s, 1.0 / 8000.0, 0.25, 1.0 / 48.0);
        self.max_snow_particles = self.max_snow_particles.min(MAX_SNOW_PARTICLES);
        self.max_rain_particles = self.max_rain_particles.min(MAX_RAIN_PARTICLES);
        self
    }

    /// Deterministic active draw counts after intensity and capacity limits.
    #[must_use]
    pub fn active_counts(&self) -> PrecipitationCounts {
        let weather = self.sanitized();
        let snow = (weather.max_snow_particles as f32 * weather.snow_intensity).round() as u32;
        let near = (snow as f32 * weather.snow_near_fraction).round() as u32;
        let rain = (weather.max_rain_particles as f32 * weather.rain_intensity).round() as u32;
        PrecipitationCounts {
            snow,
            snow_near: near.min(snow),
            rain,
        }
    }
}

/// Settings for the near-drop liquid-lens optical LOD.
///
/// The lens is a **presentation-only partition** of the active deterministic
/// rain ids: it reuses the same sampled 0.5–5 mm diameters, terminal speeds
/// and wind scales, but places a bounded near-field candidate set on screen.
/// It never changes weather, wetness, puddles or collision state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecipitationLensSettings {
    /// Master switch. The default is off so existing rain/snow output is
    /// pixel-equivalent to the streak-only path.
    pub enabled: bool,
    /// Number of deterministic rain ids reserved for the near-lens partition.
    pub candidate_count: u32,
    /// Final optical strength in `[0, 1]`; zero is a no-op.
    pub strength: f32,
    /// Closest and farthest camera-space candidate distance, in metres.
    pub near_min_m: f32,
    pub near_max_m: f32,
    /// Preview-only isolation: draw just this deterministic rain id. `None`
    /// keeps the normal partition. This is a capture aid, never a new drop.
    pub only_id: Option<u32>,
}

impl Default for PrecipitationLensSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            candidate_count: 0,
            strength: 0.0,
            near_min_m: 0.3,
            near_max_m: 2.0,
            only_id: None,
        }
    }
}

impl PrecipitationLensSettings {
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.candidate_count = self.candidate_count.min(MAX_RAIN_LENS_CANDIDATES);
        self.strength = finite_clamp(self.strength, 0.0, 1.0, 0.0);
        self.near_min_m = finite_clamp(self.near_min_m, 0.2, 6.0, 0.3);
        self.near_max_m = finite_clamp(self.near_max_m, 0.25, 8.0, 2.0);
        if self.near_max_m < self.near_min_m + 0.05 {
            self.near_max_m = self.near_min_m + 0.05;
        }
        self
    }

    /// Whether this configuration can submit any lens work. A closed shutter
    /// or diameter gate is evaluated per deterministic candidate in the
    /// shader; this switch is only the cheap default-path guard.
    #[must_use]
    pub fn active(self, counts: PrecipitationCounts) -> bool {
        let settings = self.sanitized();
        settings.enabled
            && settings.strength > 0.0
            && settings.candidate_count > 0
            && counts.rain > 0
    }

    /// The partition size for this frame: the first N active rain ids.
    #[must_use]
    pub fn partition_count(self, counts: PrecipitationCounts) -> u32 {
        if !self.active(counts) {
            0
        } else {
            self.sanitized().candidate_count.min(counts.rain)
        }
    }

    /// Number of lens instances actually submitted. A focused preview draws
    /// one instance; the normal partition draws every reserved id.
    #[must_use]
    pub fn submitted_count(self, counts: PrecipitationCounts) -> u32 {
        if !self.active(counts) {
            return 0;
        }
        let settings = self.sanitized();
        let limit = settings.candidate_count.min(counts.rain);
        match settings.only_id {
            Some(id) if id < limit => 1,
            Some(_) => 0,
            None => limit,
        }
    }
}

/// Counts actually submitted by the pass for one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrecipitationCounts {
    pub snow: u32,
    pub snow_near: u32,
    pub rain: u32,
}

impl PrecipitationCounts {
    #[must_use]
    pub const fn total(self) -> u32 {
        self.snow + self.rain
    }

    #[must_use]
    pub const fn draw_calls(self) -> u32 {
        (self.snow > 0) as u32 + (self.rain > 0) as u32
    }
}

/// Per-frame camera, time, viewport and lighting snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecipitationFrame {
    pub view_projection: Mat4,
    pub camera_position: Vec3,
    pub camera_right: Vec3,
    pub camera_up: Vec3,
    /// Vertical focal length in pixels for the frame's viewport. Stored
    /// explicitly because `view_projection[1][1]` mixes rotation and scale.
    pub focal_px: f32,
    pub time_s: f32,
    pub viewport: [u32; 2],
    pub light_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub sun_direction: Vec3,
}

impl PrecipitationFrame {
    /// Build the frame from the renderer's existing perspective camera.
    #[must_use]
    pub fn from_perspective_camera(
        camera: &crate::PerspectiveCamera3D,
        viewport: [u32; 2],
        time_s: f32,
        light_color: [f32; 3],
        ambient_color: [f32; 3],
        sun_direction: Vec3,
    ) -> Self {
        Self {
            view_projection: camera.view_projection_matrix(),
            camera_position: camera.position,
            camera_right: camera.rotation * Vec3::X,
            camera_up: camera.rotation * Vec3::Y,
            focal_px: camera.projection_matrix().y_axis.y.abs() * viewport[1].max(1) as f32 * 0.5,
            time_s,
            viewport: [viewport[0].max(1), viewport[1].max(1)],
            light_color,
            ambient_color,
            sun_direction: sun_direction.normalize_or_zero(),
        }
    }

    fn is_finite(&self) -> bool {
        self.view_projection
            .to_cols_array()
            .iter()
            .chain(self.camera_position.as_ref())
            .chain(self.camera_right.as_ref())
            .chain(self.camera_up.as_ref())
            .chain(std::iter::once(&self.focal_px))
            .chain(self.light_color.iter())
            .chain(self.ambient_color.iter())
            .chain(self.sun_direction.as_ref())
            .all(|value| value.is_finite())
            && self.time_s.is_finite()
    }

    /// Vertical focal length in pixels, derived from projection[1][1].
    #[must_use]
    pub fn focal_pixels(&self) -> f32 {
        self.focal_px
    }
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn unit_from_seed(seed: u32) -> f32 {
    ((hash_u32(seed) >> 8) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn rand01(id: u32, salt: u32) -> f32 {
    unit_from_seed(id.wrapping_add(salt).wrapping_mul(0x9e37_79b9))
}

#[inline]
fn wrap_mod(value: f32, extent: f32) -> f32 {
    value - extent * (value / extent).floor()
}

fn wrap_around_camera(position: Vec3, camera: Vec3, extent: f32) -> Vec3 {
    let half = extent * 0.5;
    let rel = position - camera;
    Vec3::new(
        wrap_mod(rel.x + half, extent) - half,
        wrap_mod(rel.y + half, extent) - half,
        wrap_mod(rel.z + half, extent) - half,
    )
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Sampled snowflake properties. The WGSL vertex shader uses the identical
/// hash, size, habit, speed and flutter decisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnowSample {
    pub diameter_m: f32,
    pub habit: SnowHabit,
    pub terminal_speed_mps: f32,
    pub wind_scale: f32,
    pub flutter_amplitude_m: f32,
    pub flutter_frequency_hz: f32,
    pub flutter_phase: f32,
    pub rotation_rad: f32,
    pub spin_rad_per_s: f32,
}

/// Deterministic per-id snow sample.
#[must_use]
pub fn snow_sample(id: u32) -> SnowSample {
    let q = rand01(id, SALT_SIZE);
    let diameter_m = mix(SNOW_MIN_DIAMETER_M, SNOW_MAX_DIAMETER_M, q.powf(2.2));
    let h = rand01(id, SALT_HABIT);
    let habit = if h < 0.16 {
        SnowHabit::Plate
    } else if h < 0.62 {
        SnowHabit::Dendrite
    } else if h < 0.78 {
        SnowHabit::Needle
    } else {
        SnowHabit::Aggregate
    };
    let size_t = ((diameter_m - SNOW_MIN_DIAMETER_M) / (SNOW_MAX_DIAMETER_M - SNOW_MIN_DIAMETER_M))
        .clamp(0.0, 1.0);
    let speed_r = rand01(id, SALT_SPEED);
    let mut terminal_speed_mps = mix(0.95, 1.75, speed_r) + 0.28 * size_t;
    match habit {
        SnowHabit::Aggregate => terminal_speed_mps += 0.10,
        SnowHabit::Needle => terminal_speed_mps -= 0.08,
        SnowHabit::Plate | SnowHabit::Dendrite => {}
    }
    SnowSample {
        diameter_m,
        habit,
        terminal_speed_mps: terminal_speed_mps.clamp(0.85, 2.05),
        wind_scale: mix(1.06, 0.76, size_t),
        flutter_amplitude_m: mix(0.22, 0.07, size_t) * (0.70 + 0.30 * rand01(id, SALT_FLUTTER_AMP)),
        flutter_frequency_hz: mix(0.8, 1.7, rand01(id, SALT_FLUTTER_FREQ)),
        flutter_phase: rand01(id, SALT_PHASE) * TAU,
        rotation_rad: rand01(id, SALT_ROT) * TAU,
        spin_rad_per_s: (rand01(id, SALT_SPIN) * 2.0 - 1.0) * 1.35,
    }
}

/// Deterministic per-id rain drop sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainSample {
    pub diameter_mm: f32,
    pub terminal_speed_mps: f32,
    pub wind_scale: f32,
}

/// Truncated exponential drop-size sample. `lambda = 2.2 / mm` gives a
/// plausible heavy-rain mixture from 0.5 to 5.0 mm without randomness outside
/// the particle id.
#[must_use]
pub fn rain_sample(id: u32) -> RainSample {
    let u = rand01(id, SALT_RAIN_U);
    let span = RAIN_MAX_DIAMETER_MM - RAIN_MIN_DIAMETER_MM;
    let survival = (-RAIN_SIZE_LAMBDA_PER_MM * span).exp();
    let x = 1.0 - u * (1.0 - survival);
    let diameter_mm = (RAIN_MIN_DIAMETER_MM - x.ln() / RAIN_SIZE_LAMBDA_PER_MM)
        .clamp(RAIN_MIN_DIAMETER_MM, RAIN_MAX_DIAMETER_MM);
    RainSample {
        diameter_mm,
        terminal_speed_mps: rain_terminal_speed_mps(diameter_mm),
        wind_scale: 0.94 + 0.10 * rand01(id, SALT_RAIN_SPEED),
    }
}

/// Atlas/Gunn–Kinzer terminal-speed fit for liquid drops, m/s from mm.
#[must_use]
pub fn rain_terminal_speed_mps(diameter_mm: f32) -> f32 {
    (9.65 - 10.3 * (-0.6 * diameter_mm.max(0.0)).exp()).clamp(1.5, 9.6)
}

/// Projected diameter in pixels for a physical diameter at a view depth.
#[must_use]
pub fn projected_diameter_px(diameter_m: f32, view_depth_m: f32, focal_px: f32) -> f32 {
    if !diameter_m.is_finite() || !view_depth_m.is_finite() || !focal_px.is_finite() {
        return 0.0;
    }
    diameter_m * focal_px / view_depth_m.max(1.0e-4)
}

/// Screen-space snow LOD class. Diameter, not raw distance, selects the tier.
#[must_use]
pub fn snow_pixel_class(projected_diameter_px: f32) -> SnowPixelClass {
    if !(projected_diameter_px >= SNOW_STAR_MIN_PX) {
        SnowPixelClass::Splat
    } else if projected_diameter_px < SNOW_BRANCH_MIN_PX {
        SnowPixelClass::Star
    } else if projected_diameter_px < SNOW_HERO_MIN_PX {
        SnowPixelClass::Branch
    } else {
        SnowPixelClass::Hero
    }
}

/// CPU mirror of the vertex-shader snow displacement. Returns `None` outside
/// the active snow count. The world position is wrapped into the appropriate
/// camera-centred cube (the near shell or the far field).
#[must_use]
pub fn snow_particle_position_m(
    id: u32,
    frame: &PrecipitationFrame,
    weather: &PrecipitationWeather,
    counts: PrecipitationCounts,
) -> Option<[f32; 3]> {
    if id >= counts.snow {
        return None;
    }
    let weather = weather.sanitized();
    let sample = snow_sample(id);
    let near = id < counts.snow_near;
    let extent = if near {
        weather.snow_near_extent_m
    } else {
        weather.snow_extent_m
    };
    let salt = if near { SALT_NEAR_OFFSET } else { 0 };
    let base = Vec3::new(
        rand01(id, SALT_BASE_X + salt),
        rand01(id, SALT_BASE_Y + salt),
        rand01(id, SALT_BASE_Z + salt),
    ) * extent;
    let wind = Vec3::from_array(weather.wind_mps) * sample.wind_scale;
    let t = frame.time_s;
    let phase = sample.flutter_phase;
    let omega = TAU * sample.flutter_frequency_hz;
    let amp = sample.flutter_amplitude_m;
    let flutter = Vec3::new(
        (omega * t + phase).sin() * amp,
        (omega * 0.61 * t + phase * 1.3).sin() * amp * 0.28,
        (omega * 0.77 * t + phase * 0.7).cos() * amp,
    );
    let gust = 0.11 * (t * 0.31 + phase * 1.7).sin();
    let drift =
        Vec3::new(wind.x, wind.y - sample.terminal_speed_mps, wind.z) * t + flutter + wind * gust;
    let rel = wrap_around_camera(base + drift, frame.camera_position, extent);
    Some((frame.camera_position + rel).to_array())
}

/// CPU mirror of the rain-wrap position.
#[must_use]
pub fn rain_particle_position_m(
    id: u32,
    frame: &PrecipitationFrame,
    weather: &PrecipitationWeather,
    counts: PrecipitationCounts,
) -> Option<[f32; 3]> {
    if id >= counts.rain {
        return None;
    }
    let weather = weather.sanitized();
    let sample = rain_sample(id);
    let extent = weather.rain_extent_m;
    let base = Vec3::new(
        rand01(id, SALT_RAIN_BASE_X),
        rand01(id, SALT_RAIN_BASE_Y),
        rand01(id, SALT_RAIN_BASE_Z),
    ) * extent;
    let wind = Vec3::from_array(weather.wind_mps) * sample.wind_scale;
    let drift = Vec3::new(wind.x, wind.y - sample.terminal_speed_mps, wind.z) * frame.time_s;
    let rel = wrap_around_camera(base + drift, frame.camera_position, extent);
    Some((frame.camera_position + rel).to_array())
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    if !value.is_finite() || !(edge1 > edge0) {
        return 0.0;
    }
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Continuous near-drop lens diameter gate: zero below/at 3 px, soft lens
/// from 3–6 px, full hero form at 6 px and above.
#[must_use]
pub fn rain_lens_size_gate_px(diameter_px: f32) -> f32 {
    smoothstep(
        RAIN_LENS_MIN_DIAMETER_PX,
        RAIN_LENS_FULL_DIAMETER_PX,
        diameter_px,
    )
}

/// Continuous shutter gate: full lens at ≤1 diameter of smear per exposure,
/// fading to zero by 1.25 diameters. At the default 1/48 s gameplay shutter
/// this is zero even for a 5 mm drop, so the streak path is unchanged.
#[must_use]
pub fn rain_lens_motion_gate(diameter_mm: f32, speed_mps: f32, shutter_s: f32) -> f32 {
    if !diameter_mm.is_finite()
        || !speed_mps.is_finite()
        || !shutter_s.is_finite()
        || diameter_mm <= 0.0
        || shutter_s <= 0.0
    {
        return 0.0;
    }
    let ratio = speed_mps * shutter_s / (diameter_mm * 0.001);
    1.0 - smoothstep(1.0, RAIN_LENS_MAX_SMEAR_DIAMETERS, ratio)
}

/// One deterministic near-lens candidate as the CPU mirror of the vertex
/// shader. `gate` already includes the configured optical strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainLensCandidate {
    pub id: u32,
    pub screen_uv: [f32; 2],
    pub distance_m: f32,
    pub diameter_mm: f32,
    pub diameter_px: f32,
    pub smear_px: f32,
    pub smear_diameters: f32,
    pub size_gate: f32,
    pub motion_gate: f32,
    pub gate: f32,
}

/// Evaluate one candidate from the presentation-only near-lens partition of
/// the live rain field. Positions are deterministic in the same rain `id`
/// and span the viewport at `near_min_m..near_max_m`; diameters, terminal
/// speeds and wind scales are the same samples as the normal rain pass.
#[must_use]
pub fn rain_lens_candidate(
    id: u32,
    frame: &PrecipitationFrame,
    weather: &PrecipitationWeather,
    settings: &PrecipitationLensSettings,
) -> Option<RainLensCandidate> {
    let settings = settings.sanitized();
    let weather = weather.sanitized();
    let counts = weather.active_counts();
    let limit = settings.partition_count(counts);
    if id >= limit
        || settings.only_id.is_some_and(|only_id| only_id != id)
        || !frame.is_finite()
        || frame.focal_px <= 0.0
    {
        return None;
    }
    let sample = rain_sample(id);
    let distance = {
        let t = rand01(id, SALT_RAIN_LENS_Z).powf(1.7);
        settings.near_min_m + (settings.near_max_m - settings.near_min_m) * t
    };
    let nx = rand01(id, SALT_RAIN_LENS_X) * 2.0 - 1.0;
    let ny = rand01(id, SALT_RAIN_LENS_Y) * 2.0 - 1.0;
    let tan_x = frame.viewport[0] as f32 / (2.0 * frame.focal_px);
    let tan_y = frame.viewport[1] as f32 / (2.0 * frame.focal_px);
    let forward = -(frame.camera_right.cross(frame.camera_up));
    let center = frame.camera_position
        + forward * distance
        + frame.camera_right * (nx * distance * tan_x)
        + frame.camera_up * (ny * distance * tan_y);
    let clip = frame.view_projection * center.extend(1.0);
    if clip.w <= 0.08 || !clip.is_finite() {
        return None;
    }
    let diameter_px = projected_diameter_px(sample.diameter_mm * 0.001, clip.w, frame.focal_px);
    let wind = Vec3::from_array(weather.wind_mps) * sample.wind_scale;
    let speed = Vec3::new(wind.x, wind.y - sample.terminal_speed_mps, wind.z).length();
    let smear_px = speed * weather.shutter_s * frame.focal_px / clip.w;
    let smear_diameters = smear_px / diameter_px.max(0.0001);
    let size_gate = rain_lens_size_gate_px(diameter_px);
    let motion_gate = rain_lens_motion_gate(sample.diameter_mm, speed, weather.shutter_s);
    let gate = size_gate * motion_gate * settings.strength;
    Some(RainLensCandidate {
        id,
        screen_uv: [(clip.x / clip.w) * 0.5 + 0.5, 0.5 - (clip.y / clip.w) * 0.5],
        distance_m: clip.w,
        diameter_mm: sample.diameter_mm,
        diameter_px,
        smear_px,
        smear_diameters,
        size_gate,
        motion_gate,
        gate,
    })
}

/// Candidates that would survive the on-screen diameter and shutter gate
/// before the final scene-depth test. Used for native capture receipts.
#[must_use]
pub fn rain_lens_candidates(
    frame: &PrecipitationFrame,
    weather: &PrecipitationWeather,
    settings: &PrecipitationLensSettings,
) -> Vec<RainLensCandidate> {
    let counts = weather.sanitized().active_counts();
    let limit = settings.sanitized().partition_count(counts);
    (0..limit)
        .filter_map(|id| rain_lens_candidate(id, frame, weather, settings))
        .filter(|candidate| candidate.gate > 0.001)
        .collect()
}

/// Classify every active snowflake by the same projected-diameter LOD rule as
/// the shader. This is a CPU receipt helper, not a draw list: it does not
/// perform viewport/edge clipping, so the totals describe the population
/// before raster culling.
#[must_use]
pub fn snow_lod_counts(
    frame: &PrecipitationFrame,
    weather: &PrecipitationWeather,
    counts: PrecipitationCounts,
) -> [u32; 4] {
    let mut out = [0_u32; 4];
    for id in 0..counts.snow {
        let Some(position) = snow_particle_position_m(id, frame, weather, counts) else {
            continue;
        };
        let clip = frame.view_projection * Vec4::new(position[0], position[1], position[2], 1.0);
        if clip.w <= 0.08 {
            continue;
        }
        let diameter_px = projected_diameter_px(snow_sample(id).diameter_m, clip.w, frame.focal_px);
        let index = match snow_pixel_class(diameter_px) {
            SnowPixelClass::Splat => 0,
            SnowPixelClass::Star => 1,
            SnowPixelClass::Branch => 2,
            SnowPixelClass::Hero => 3,
        };
        out[index] += 1;
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct PrecipitationUniforms {
    view_projection: [[f32; 4]; 4],
    camera_time: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    light_color: [f32; 4],
    ambient_color: [f32; 4],
    sun_time: [f32; 4],
    wind_shutter: [f32; 4],
    snow: [f32; 4],
    snow_far: [f32; 4],
    rain: [f32; 4],
    lens: [f32; 4],
    lens_focus: [f32; 4],
    viewport: [f32; 4],
}

impl PrecipitationUniforms {
    fn new(
        frame: &PrecipitationFrame,
        weather: &PrecipitationWeather,
        counts: PrecipitationCounts,
        lens: Option<&PrecipitationLensSettings>,
    ) -> Self {
        let width = frame.viewport[0].max(1) as f32;
        let height = frame.viewport[1].max(1) as f32;
        let lens_settings = lens
            .map(|settings| settings.sanitized())
            .filter(|settings| settings.active(counts));
        let lens = lens_settings
            .map(|settings| {
                [
                    settings.partition_count(counts) as f32,
                    settings.strength,
                    settings.near_min_m,
                    settings.near_max_m,
                ]
            })
            .unwrap_or([0.0; 4]);
        let lens_focus = [
            lens_settings
                .and_then(|settings| settings.only_id)
                .map_or(-1.0, |id| id as f32),
            0.0,
            0.0,
            0.0,
        ];
        Self {
            view_projection: frame.view_projection.to_cols_array_2d(),
            camera_time: [
                frame.camera_position.x,
                frame.camera_position.y,
                frame.camera_position.z,
                frame.time_s,
            ],
            camera_right: [
                frame.camera_right.x,
                frame.camera_right.y,
                frame.camera_right.z,
                0.0,
            ],
            camera_up: [frame.camera_up.x, frame.camera_up.y, frame.camera_up.z, 0.0],
            light_color: [
                frame.light_color[0],
                frame.light_color[1],
                frame.light_color[2],
                0.0,
            ],
            ambient_color: [
                frame.ambient_color[0],
                frame.ambient_color[1],
                frame.ambient_color[2],
                0.0,
            ],
            sun_time: [
                frame.sun_direction.x,
                frame.sun_direction.y,
                frame.sun_direction.z,
                0.0,
            ],
            wind_shutter: [
                weather.wind_mps[0],
                weather.wind_mps[1],
                weather.wind_mps[2],
                weather.shutter_s,
            ],
            snow: [
                weather.snow_intensity,
                counts.snow as f32,
                counts.snow_near as f32,
                weather.snow_near_extent_m,
            ],
            snow_far: [weather.snow_extent_m, frame.focal_px, 0.0, 0.0],
            rain: [
                weather.rain_intensity,
                counts.rain as f32,
                weather.rain_extent_m,
                0.0,
            ],
            lens,
            lens_focus,
            viewport: [width, height, 1.0 / width, 1.0 / height],
        }
    }
}

/// The shared WGSL shader. `vs_snow` and `vs_rain` call the same particle
/// vertex function with an explicit kind; both use `fs`.
pub const PRECIPITATION_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;
const PI: f32 = 3.14159265359;
const SNOW_MIN_D: f32 = 0.0006;
const SNOW_MAX_D: f32 = 0.012;
const SNOW_STAR_MIN_PX: f32 = 1.25;
const SNOW_BRANCH_MIN_PX: f32 = 3.0;
const SNOW_HERO_MIN_PX: f32 = 10.0;
const SNOW_SUBPIXEL_QUAD_PX: f32 = 1.25;
const RAIN_MIN_MM: f32 = 0.5;
const RAIN_MAX_MM: f32 = 5.0;
const RAIN_LAMBDA: f32 = 2.2;

struct PrecipitationUniforms {
    view_projection: mat4x4<f32>,
    camera_time: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    light_color: vec4<f32>,
    ambient_color: vec4<f32>,
    sun_time: vec4<f32>,
    wind_shutter: vec4<f32>,
    snow: vec4<f32>,
    snow_far: vec4<f32>,
    rain: vec4<f32>,
    lens: vec4<f32>,
    lens_focus: vec4<f32>,
    viewport: vec4<f32>,
}

@group(0) @binding(0) var<uniform> precip: PrecipitationUniforms;

struct PrecipitationVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) @interpolate(flat) shape: vec4<f32>,
    @location(2) @interpolate(flat) weight: vec4<f32>,
    @location(3) world_center: vec3<f32>,
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn unit_from_seed(seed: u32) -> f32 {
    return f32(hash_u32(seed) >> 8u) * (1.0 / 16777216.0);
}

fn rand01(id: u32, salt: u32) -> f32 {
    return unit_from_seed((id + salt) * 0x9e3779b9u);
}

fn wrap_mod(x: f32, m: f32) -> f32 {
    return x - m * floor(x / m);
}

fn snow_diameter_m(id: u32) -> f32 {
    let q = rand01(id, 0x11u);
    return mix(SNOW_MIN_D, SNOW_MAX_D, pow(q, 2.2));
}

fn snow_habit_id(id: u32) -> f32 {
    let h = rand01(id, 0x23u);
    if (h < 0.16) { return 0.0; }
    if (h < 0.62) { return 1.0; }
    if (h < 0.78) { return 2.0; }
    return 3.0;
}

fn snow_terminal_speed(id: u32, d_m: f32, habit: f32) -> f32 {
    let size_t = clamp((d_m - SNOW_MIN_D) / (SNOW_MAX_D - SNOW_MIN_D), 0.0, 1.0);
    let rs = rand01(id, 0x7du);
    var v = mix(0.95, 1.75, rs) + 0.28 * size_t;
    if (habit > 2.5) { v = v + 0.10; }
    else if (habit > 1.5) { v = v - 0.08; }
    return clamp(v, 0.85, 2.05);
}

fn snow_wind_scale(d_m: f32) -> f32 {
    let size_t = clamp((d_m - SNOW_MIN_D) / (SNOW_MAX_D - SNOW_MIN_D), 0.0, 1.0);
    return mix(1.06, 0.76, size_t);
}

fn snow_rotation(id: u32) -> f32 {
    return rand01(id, 0xc5u) * TAU;
}

fn snow_spin(id: u32) -> f32 {
    return (rand01(id, 0xd7u) * 2.0 - 1.0) * 1.35;
}

fn snow_flutter_amp(id: u32, d_m: f32) -> f32 {
    let size_t = clamp((d_m - SNOW_MIN_D) / (SNOW_MAX_D - SNOW_MIN_D), 0.0, 1.0);
    return mix(0.22, 0.07, size_t) * (0.70 + 0.30 * rand01(id, 0x8fu));
}

fn snow_flutter_freq(id: u32) -> f32 {
    return mix(0.8, 1.7, rand01(id, 0xa1u));
}

fn snow_phase(id: u32) -> f32 {
    return rand01(id, 0xb3u) * TAU;
}

fn rain_diameter_mm(id: u32) -> f32 {
    let u = rand01(id, 0x101u);
    let span = RAIN_MAX_MM - RAIN_MIN_MM;
    let survival = exp(-RAIN_LAMBDA * span);
    let x = 1.0 - u * (1.0 - survival);
    return clamp(RAIN_MIN_MM - log(x) / RAIN_LAMBDA, RAIN_MIN_MM, RAIN_MAX_MM);
}

fn rain_terminal_speed(d_mm: f32) -> f32 {
    return clamp(9.65 - 10.3 * exp(-0.6 * d_mm), 1.5, 9.6);
}

fn rain_wind_scale(id: u32) -> f32 {
    return 0.94 + 0.10 * rand01(id, 0x113u);
}

const RAIN_LENS_MIN_PX: f32 = 3.0;
const RAIN_LENS_FULL_PX: f32 = 6.0;
const RAIN_LENS_MAX_SMEAR: f32 = 1.25;
const RAIN_LENS_MIN_GATE: f32 = 0.001;

fn rain_lens_distance(id: u32) -> f32 {
    return mix(precip.lens.z, precip.lens.w, pow(rand01(id, 0x211u), 1.7));
}

fn rain_lens_diameter_px(id: u32) -> f32 {
    return rain_diameter_mm(id) * 0.001 * precip.snow_far.y
        / max(rain_lens_distance(id), 0.0001);
}

fn rain_lens_gate_for_id(id: u32) -> f32 {
    if (precip.lens.x <= 0.0 || precip.lens.y <= 0.0 || f32(id) >= precip.lens.x) {
        return 0.0;
    }
    if (precip.lens_focus.x >= 0.0 && f32(id) != precip.lens_focus.x) {
        return 0.0;
    }
    let d_mm = rain_diameter_mm(id);
    let distance = rain_lens_distance(id);
    let d_px = rain_lens_diameter_px(id);
    let wind = precip.wind_shutter.xyz * rain_wind_scale(id);
    let speed = length(vec3<f32>(wind.x, wind.y - rain_terminal_speed(d_mm), wind.z));
    let smear_px = speed * precip.wind_shutter.w * precip.snow_far.y / max(distance, 0.0001);
    let ratio = smear_px / max(d_px, 0.0001);
    return smoothstep(RAIN_LENS_MIN_PX, RAIN_LENS_FULL_PX, d_px)
        * (1.0 - smoothstep(1.0, RAIN_LENS_MAX_SMEAR, ratio)) * precip.lens.y;
}

fn cull_out() -> PrecipitationVertexOut {
    var out: PrecipitationVertexOut;
    out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.shape = vec4<f32>(0.0);
    out.weight = vec4<f32>(0.0);
    out.world_center = vec3<f32>(0.0);
    return out;
}

fn quad_corner(vid: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    return corners[vid % 6u];
}

fn wrap_around_camera(position: vec3<f32>, camera: vec3<f32>, extent: f32) -> vec3<f32> {
    let half = extent * 0.5;
    let rel = position - camera;
    return vec3<f32>(
        wrap_mod(rel.x + half, extent) - half,
        wrap_mod(rel.y + half, extent) - half,
        wrap_mod(rel.z + half, extent) - half
    );
}

fn snow_vertex(vid: u32, id: u32) -> PrecipitationVertexOut {
    if (f32(id) >= precip.snow.y || precip.snow.x <= 0.001) { return cull_out(); }
    let camera = precip.camera_time.xyz;
    let time = precip.camera_time.w;
    let near = f32(id) < precip.snow.z;
    let extent = select(precip.snow_far.x, precip.snow.w, near);
    let half_extent = extent * 0.5;
    let salt_base = select(0u, 0x1000u, near);
    let base = vec3<f32>(
        rand01(id, 0x35u + salt_base),
        rand01(id, 0x47u + salt_base),
        rand01(id, 0x59u + salt_base)
    ) * extent;
    let diameter = snow_diameter_m(id);
    let habit = snow_habit_id(id);
    let terminal = snow_terminal_speed(id, diameter, habit);
    let wind_scale = snow_wind_scale(diameter);
    let phase = snow_phase(id);
    let amp = snow_flutter_amp(id, diameter);
    let omega = TAU * snow_flutter_freq(id);
    let wind = precip.wind_shutter.xyz * wind_scale;
    let flutter = vec3<f32>(
        sin(omega * time + phase) * amp,
        sin(omega * 0.61 * time + phase * 1.3) * amp * 0.28,
        cos(omega * 0.77 * time + phase * 0.7) * amp
    );
    let gust = 0.11 * sin(time * 0.31 + phase * 1.7);
    let drift = vec3<f32>(wind.x, wind.y - terminal, wind.z) * time + flutter + wind * gust;
    let rel = wrap_around_camera(base + drift, camera, extent);
    let center = camera + rel;
    let edge = max(abs(rel.x), max(abs(rel.y), abs(rel.z))) / half_extent;
    let edge_fade = 1.0 - smoothstep(0.78, 1.0, edge);
    let distance = length(rel);
    let near_fade = smoothstep(0.12, 0.35, distance);
    let fade = min(edge_fade, near_fade);
    if (fade <= 0.002) { return cull_out(); }
    let center_clip = precip.view_projection * vec4<f32>(center, 1.0);
    if (center_clip.w <= 0.08) { return cull_out(); }
    let focal_px = precip.snow_far.y;
    let diameter_px = diameter * focal_px / center_clip.w;
    var quad_d = diameter;
    var energy = 1.0;
    var subpixel = 0.0;
    if (diameter_px < SNOW_STAR_MIN_PX) {
        quad_d = diameter * (SNOW_SUBPIXEL_QUAD_PX / max(diameter_px, 0.0001));
        energy = (diameter_px * diameter_px) / (SNOW_SUBPIXEL_QUAD_PX * SNOW_SUBPIXEL_QUAD_PX) * 0.977;
        subpixel = 1.0;
    }
    let angle = snow_rotation(id) + snow_spin(id) * time;
    let right = precip.camera_right.xyz;
    let up = precip.camera_up.xyz;
    let axis_x = right * cos(angle) + up * sin(angle);
    let axis_y = -right * sin(angle) + up * cos(angle);
    let c = quad_corner(vid);
    let radius = quad_d * 0.5;
    let world_pos = center + axis_x * c.x * radius + axis_y * c.y * radius;
    var out: PrecipitationVertexOut;
    out.clip_position = precip.view_projection * vec4<f32>(world_pos, 1.0);
    out.local_uv = c;
    out.shape = vec4<f32>(habit, rand01(id, 0xe9u), max(diameter_px, 0.0001), subpixel);
    out.weight = vec4<f32>(fade * energy, 0.0, 0.0, 0.0);
    out.world_center = center;
    return out;
}

fn rain_vertex(vid: u32, id: u32) -> PrecipitationVertexOut {
    if (f32(id) >= precip.rain.y || precip.rain.x <= 0.001) { return cull_out(); }
    // When the near-lens LOD is enabled, only ids that actually pass its
    // diameter and shutter gates leave the ordinary streak population.
    // If the lens is off/gated closed this condition is never taken, which
    // keeps the gameplay path pixel-equivalent to the old streak output.
    if (rain_lens_gate_for_id(id) > RAIN_LENS_MIN_GATE) { return cull_out(); }
    let camera = precip.camera_time.xyz;
    let time = precip.camera_time.w;
    let extent = precip.rain.z;
    let half_extent = extent * 0.5;
    let base = vec3<f32>(
        rand01(id, 0x125u),
        rand01(id, 0x137u),
        rand01(id, 0x149u)
    ) * extent;
    let d_mm = rain_diameter_mm(id);
    let diameter = d_mm * 0.001;
    let terminal = rain_terminal_speed(d_mm);
    let wind_scale = rain_wind_scale(id);
    let wind = precip.wind_shutter.xyz * wind_scale;
    let vel = vec3<f32>(wind.x, wind.y - terminal, wind.z);
    let rel = wrap_around_camera(base + vel * time, camera, extent);
    let center = camera + rel;
    let edge = max(abs(rel.x), max(abs(rel.y), abs(rel.z))) / half_extent;
    let edge_fade = 1.0 - smoothstep(0.78, 1.0, edge);
    let distance = length(rel);
    let near_fade = smoothstep(0.28, 0.85, distance);
    let fade = min(edge_fade, near_fade);
    if (fade <= 0.002) { return cull_out(); }
    let center_clip = precip.view_projection * vec4<f32>(center, 1.0);
    if (center_clip.w <= 0.08) { return cull_out(); }
    let focal_px = precip.snow_far.y;
    let width_px = diameter * focal_px / center_clip.w;
    let raw_len = max(length(vel) * precip.wind_shutter.w, 0.025);
    let len_px = raw_len * focal_px / center_clip.w;
    let width_scale = max(1.0, 1.05 / max(width_px, 0.0001));
    let length_scale = max(1.0, 1.35 / max(len_px, 0.0001));
    let energy = 1.0 / (width_scale * length_scale);
    let right = precip.camera_right.xyz;
    let up = precip.camera_up.xyz;
    let view_v = vec2<f32>(dot(vel, right), dot(vel, up));
    let view_len = length(view_v);
    var dir = vec2<f32>(0.0, 1.0);
    if (view_len > 0.0001) { dir = view_v / view_len; }
    let axis_y = right * dir.x + up * dir.y;
    let axis_x = right * (-dir.y) + up * dir.x;
    let c = quad_corner(vid);
    let world_pos = center
        + axis_x * c.x * diameter * width_scale * 0.5
        + axis_y * c.y * raw_len * length_scale * 0.5;
    var out: PrecipitationVertexOut;
    out.clip_position = precip.view_projection * vec4<f32>(world_pos, 1.0);
    out.local_uv = c;
    out.shape = vec4<f32>(0.0, rand01(id, 0x155u), width_px * width_scale, d_mm);
    out.weight = vec4<f32>(fade * energy, 1.0, 0.0, 0.0);
    out.world_center = center;
    return out;
}

@vertex
fn vs_snow(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) id: u32
) -> PrecipitationVertexOut {
    return snow_vertex(vid, id);
}

@vertex
fn vs_rain(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) id: u32
) -> PrecipitationVertexOut {
    return rain_vertex(vid, id);
}

fn sd_capsule_2d(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.0000001), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn snow_star_radius(a: f32) -> f32 {
    return 0.16 + 0.52 * pow(abs(cos(3.0 * a)), 0.7);
}

fn snow_plate_radius(a: f32) -> f32 {
    return 0.55 * (0.86 + 0.14 * pow(abs(cos(3.0 * a)), 0.8));
}

fn snow_dendrite_sdf(q: vec2<f32>, seed: f32, hero: bool) -> f32 {
    let sector = PI / 3.0;
    let angle = atan2(q.y, q.x);
    let folded = abs(angle - round(angle / sector) * sector);
    let r = length(q);
    let p = vec2<f32>(r * cos(folded), abs(r * sin(folded)));
    var d = sd_capsule_2d(p, vec2<f32>(0.0), vec2<f32>(0.93, 0.0), 0.05);
    let k = 0.82 + 0.18 * seed;
    let l0 = 0.28 * k;
    d = min(d, sd_capsule_2d(p, vec2<f32>(0.34, 0.0), vec2<f32>(0.34 + l0 * 0.57, l0 * 0.82), 0.038));
    let l1 = 0.22 * k;
    d = min(d, sd_capsule_2d(p, vec2<f32>(0.55, 0.0), vec2<f32>(0.55 + l1 * 0.57, l1 * 0.82), 0.035));
    let l2 = 0.16 * k;
    d = min(d, sd_capsule_2d(p, vec2<f32>(0.73, 0.0), vec2<f32>(0.73 + l2 * 0.57, l2 * 0.82), 0.032));
    if (hero) {
        let l3 = 0.15 * k;
        d = min(d, sd_capsule_2d(p, vec2<f32>(0.46, 0.0), vec2<f32>(0.46 + l3 * 0.57, l3 * 0.82), 0.028));
    }
    d = min(d, r - 0.18);
    return d;
}

fn snow_aggregate_sdf(q: vec2<f32>, seed: f32) -> f32 {
    let s = seed * 2.0 - 1.0;
    var d = length(q) - 0.36;
    d = min(d, length(q - vec2<f32>(0.12 + 0.16 * s, 0.24)) - 0.30);
    d = min(d, length(q - vec2<f32>(-0.25 - 0.06 * s, 0.10)) - 0.28);
    d = min(d, length(q - vec2<f32>(0.03, -0.27)) - 0.28);
    d = min(d, length(q - vec2<f32>(-0.14 + 0.08 * s, -0.15)) - 0.22);
    return d;
}

fn snow_shape_sdf(q: vec2<f32>, habit: f32, seed: f32, tier: f32) -> f32 {
    let r = length(q);
    let angle = atan2(q.y, q.x);
    if (habit < 0.5) {
        return r - snow_plate_radius(angle);
    }
    if (habit < 1.5) {
        if (tier < 0.5) { return r - snow_star_radius(angle); }
        return snow_dendrite_sdf(q, seed, tier > 1.5);
    }
    if (habit < 2.5) {
        return (length(vec2<f32>(q.x / 0.29, q.y / 0.94)) - 1.0) * 0.25;
    }
    return snow_aggregate_sdf(q, seed);
}

fn snow_lod_gain(habit: f32, tier: f32) -> f32 {
    if (habit < 0.5) { return 1.06; }
    if (habit < 1.5) {
        if (tier > 1.5) { return 0.864; }
        if (tier > 0.5) { return 0.923; }
        return 0.987;
    }
    if (habit < 2.5) { return 1.073; }
    return 1.245;
}

@fragment
fn fs(in: PrecipitationVertexOut) -> @location(0) vec4<f32> {
    let kind = in.weight.y;
    if (kind > 0.5) {
        // Rain: a narrow velocity-aligned streak. The alpha ramp is the
        // analytic pixel-footprint filter and the vertex weight already
        // carries inverse geometric inflation for subpixel drops.
        let x = in.local_uv.x;
        let y = in.local_uv.y;
        let across = exp(-3.5 * x * x);
        let along = (1.0 - smoothstep(0.82, 1.0, abs(y))) * (0.52 + 0.48 * (1.0 - y * y));
        let cov = across * along;
        let glint = exp(-18.0 * x * x) * along * 0.16;
        let light = precip.light_color.rgb;
        let ambient = precip.ambient_color.rgb;
        let tint = ambient * 0.82 + light * 0.64 + light * glint;
        let alpha = clamp(cov * in.weight.x * precip.rain.x * 0.82, 0.0, 0.92);
        return vec4<f32>(tint, alpha);
    }
    let q = in.local_uv;
    let habit = in.shape.x;
    let seed = in.shape.y;
    let dpx = in.shape.z;
    let subpixel = in.shape.w;
    var cov = 0.0;
    if (subpixel > 0.5) {
        let r2 = dot(q, q);
        cov = exp(-3.2 * r2);
    } else {
        let tier = select(select(0.0, 1.0, dpx >= SNOW_BRANCH_MIN_PX), 2.0, dpx >= SNOW_HERO_MIN_PX);
        let sd = snow_shape_sdf(q, habit, seed, tier);
        let aa = clamp(max(fwidth(q.x), fwidth(q.y)), 0.004, 1.25);
        cov = (1.0 - smoothstep(-aa, aa, sd)) * snow_lod_gain(habit, tier);
    }
    let view_dir = normalize(in.world_center - precip.camera_time.xyz);
    let sun = normalize(precip.sun_time.xyz);
    let forward_scatter = pow(max(dot(view_dir, sun), 0.0), 3.0);
    let facet = 0.86 + 0.18 * seed;
    let lit = precip.ambient_color.rgb * 0.82
        + precip.light_color.rgb * (facet + 0.24 * forward_scatter);
    let alpha = clamp(cov * in.weight.x * precip.snow.x * 0.95, 0.0, 0.94);
    return vec4<f32>(lit, alpha);
}
"#;

/// Near-drop liquid-lens shader. It is a separate pass because its fragment
/// stage reads the resolved opaque scene colour (the precipitation colour
/// attachment cannot sample itself). The lens is a presentation-only optical
/// LOD of the same deterministic rain ids, presented on a near-screen
/// partition; it never owns weather, wetness or collision state.
pub const PRECIPITATION_LENS_WGSL: &str = r#"
const LENS_MIN_PX: f32 = 3.0;
const LENS_FULL_PX: f32 = 6.0;
const LENS_HERO_FULL_PX: f32 = 18.0;
const LENS_MAX_SMEAR: f32 = 1.25;
const LENS_MIN_GATE: f32 = 0.001;
const LENS_F0: f32 = 0.02;

struct PrecipitationUniforms {
    view_projection: mat4x4<f32>,
    camera_time: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    light_color: vec4<f32>,
    ambient_color: vec4<f32>,
    sun_time: vec4<f32>,
    wind_shutter: vec4<f32>,
    snow: vec4<f32>,
    snow_far: vec4<f32>,
    rain: vec4<f32>,
    lens: vec4<f32>,
    lens_focus: vec4<f32>,
    viewport: vec4<f32>,
}

@group(0) @binding(0) var<uniform> precip: PrecipitationUniforms;
@group(1) @binding(0) var scene_color: texture_2d<f32>;
@group(1) @binding(1) var scene_sampler: sampler;
@group(1) @binding(2) var scene_depth: texture_depth_2d;

struct LensVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) @interpolate(flat) shape: vec4<f32>,
    @location(2) @interpolate(flat) optical: vec4<f32>,
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn unit_from_seed(seed: u32) -> f32 {
    return f32(hash_u32(seed) >> 8u) * (1.0 / 16777216.0);
}

fn rand01(id: u32, salt: u32) -> f32 {
    return unit_from_seed((id + salt) * 0x9e3779b9u);
}

fn rain_diameter_mm(id: u32) -> f32 {
    let u = rand01(id, 0x101u);
    let span = 5.0 - 0.5;
    let survival = exp(-2.2 * span);
    let x = 1.0 - u * (1.0 - survival);
    return clamp(0.5 - log(x) / 2.2, 0.5, 5.0);
}

fn rain_terminal_speed(d_mm: f32) -> f32 {
    return clamp(9.65 - 10.3 * exp(-0.6 * d_mm), 1.5, 9.6);
}

fn rain_wind_scale(id: u32) -> f32 {
    return 0.94 + 0.10 * rand01(id, 0x113u);
}

fn quad_corner(vid: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    return corners[vid % 6u];
}

fn cull_out() -> LensVertexOut {
    var out: LensVertexOut;
    out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.shape = vec4<f32>(0.0);
    out.optical = vec4<f32>(0.0);
    return out;
}

fn lens_distance(id: u32) -> f32 {
    return mix(precip.lens.z, precip.lens.w, pow(rand01(id, 0x211u), 1.7));
}

@vertex
fn vs_lens(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) id: u32
) -> LensVertexOut {
    if (f32(id) >= precip.rain.y || precip.rain.x <= 0.001
        || precip.lens.x <= 0.0 || precip.lens.y <= 0.0
        || f32(id) >= precip.lens.x) {
        return cull_out();
    }
    if (precip.lens_focus.x >= 0.0 && f32(id) != precip.lens_focus.x) {
        return cull_out();
    }
    let camera = precip.camera_time.xyz;
    let focal = precip.snow_far.y;
    if (focal <= 0.001) { return cull_out(); }
    let d_mm = rain_diameter_mm(id);
    let diameter = d_mm * 0.001;
    let distance = lens_distance(id);
    let nx = rand01(id, 0x203u) * 2.0 - 1.0;
    let ny = rand01(id, 0x205u) * 2.0 - 1.0;
    let tan_x = precip.viewport.x / (2.0 * focal);
    let tan_y = precip.viewport.y / (2.0 * focal);
    let forward = -normalize(cross(precip.camera_right.xyz, precip.camera_up.xyz));
    let center = camera + forward * distance
        + precip.camera_right.xyz * (nx * distance * tan_x)
        + precip.camera_up.xyz * (ny * distance * tan_y);
    let center_clip = precip.view_projection * vec4<f32>(center, 1.0);
    if (center_clip.w <= 0.08) { return cull_out(); }
    let diameter_px = diameter * focal / center_clip.w;
    let wind = precip.wind_shutter.xyz * rain_wind_scale(id);
    let speed = length(vec3<f32>(wind.x, wind.y - rain_terminal_speed(d_mm), wind.z));
    let smear_px = speed * precip.wind_shutter.w * focal / center_clip.w;
    let smear_diameters = smear_px / max(diameter_px, 0.0001);
    let gate = smoothstep(LENS_MIN_PX, LENS_FULL_PX, diameter_px)
        * (1.0 - smoothstep(1.0, LENS_MAX_SMEAR, smear_diameters))
        * precip.lens.y;
    if (gate <= LENS_MIN_GATE) { return cull_out(); }
    let corner = quad_corner(vid);
    let world_pos = center
        + precip.camera_right.xyz * (corner.x * diameter * 0.5)
        + precip.camera_up.xyz * (corner.y * diameter * 0.5);
    var out: LensVertexOut;
    out.clip_position = precip.view_projection * vec4<f32>(world_pos, 1.0);
    out.local_uv = corner;
    out.shape = vec4<f32>(diameter_px, d_mm, gate, center_clip.z / center_clip.w);
    out.optical = vec4<f32>(rand01(id, 0x229u), 0.0, 0.0, 0.0);
    return out;
}

fn lens_scene(uv: vec2<f32>, center_uv: vec2<f32>, center_depth: f32) -> vec3<f32> {
    let uv_clamped = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let pixel = vec2<i32>(
        clamp(uv_clamped * precip.viewport.xy, vec2<f32>(0.0),
              precip.viewport.xy - vec2<f32>(1.001))
    );
    let sampled_depth = textureLoad(scene_depth, pixel, 0);
    // Do not refract a nearer occluder through the drop. The center sample is
    // the normal resolved opaque scene behind the lens; an offset tap that
    // lands in front of the lens falls back to that center.
    if (sampled_depth + 0.0001 < center_depth) {
        return textureSampleLevel(scene_color, scene_sampler, center_uv, 0.0).rgb;
    }
    return textureSampleLevel(scene_color, scene_sampler, uv_clamped, 0.0).rgb;
}

@fragment
fn fs_lens(in: LensVertexOut) -> @location(0) vec4<f32> {
    let q = in.local_uv;
    let diameter_px = in.shape.x;
    let gate = in.shape.z;
    let center_depth = in.shape.w;
    let seed = in.optical.x;
    let hero = smoothstep(LENS_FULL_PX, LENS_HERO_FULL_PX, diameter_px);
    // A small drop is nearly round; a resolved hero drop is oblate (about
    // 0.77–0.80 vertical/horizontal for the 4 mm case in the raindrop study).
    let aspect = mix(1.0, 0.79 + 0.02 * (seed * 2.0 - 1.0), hero);
    let q_lens = vec2<f32>(q.x, q.y / aspect);
    let r = length(q_lens);
    let aa = clamp(fwidth(r), 0.002, 0.30);
    let coverage = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);
    if (coverage <= 0.0) { return vec4<f32>(0.0); }
    let r2 = min(r * r, 1.0);
    let cap_h = sqrt(max(1.0 - r2, 0.0));
    let cap_normal = normalize(vec3<f32>(q_lens.x, q_lens.y, cap_h + 0.001));
    // The Gaussian height is the analytic anti-aliasing / normal proxy; the
    // hero tier blends in the spherical-cap normal for a firmer Fresnel rim.
    let g_h = exp(-3.2 * r2);
    let gaussian_normal = normalize(vec3<f32>(q_lens.x * g_h * 5.0, q_lens.y * g_h * 5.0, g_h + 0.001));
    let normal = normalize(mix(gaussian_normal, cap_normal, hero));
    let ndv = clamp(normal.z, 0.0, 1.0);
    let fresnel = LENS_F0 + (1.0 - LENS_F0) * pow(1.0 - ndv, 5.0);
    let center_uv = clamp(in.clip_position.xy * precip.viewport.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let radius_px = diameter_px * 0.5;
    // The on-axis ray is straight behind; toward the rim the effective
    // refracted direction bends to the opposite side (fit to the Snell map in
    // the study: 0.6 R ~ 20 deg, 0.95 R ~ 53 deg). This is a screen-space
    // approximation, not a ray-traced sphere.
    let bend_gain = 0.47 * min(inverseSqrt(max(1.0 - r2, 0.015)), 2.5);
    let bend_uv = -q_lens * (bend_gain * radius_px) * precip.viewport.zw;
    let source_uv = center_uv - bend_uv;
    // Four-tap prefilter plus two small chromatic-offset taps: six scene
    // samples total. The taps are bounded by the projected drop radius.
    let blur_px = min(radius_px * 0.28, 1.5);
    let bx = vec2<f32>(blur_px, 0.0) * precip.viewport.zw;
    let by = vec2<f32>(0.0, blur_px) * precip.viewport.zw;
    let base = (lens_scene(source_uv + bx + by, center_uv, center_depth)
        + lens_scene(source_uv - bx + by, center_uv, center_depth)
        + lens_scene(source_uv + bx - by, center_uv, center_depth)
        + lens_scene(source_uv - bx - by, center_uv, center_depth)) * 0.25;
    let dispersion = hero * 0.045;
    let red = lens_scene(center_uv - bend_uv * (1.0 + dispersion), center_uv, center_depth).r;
    let blue = lens_scene(center_uv - bend_uv * (1.0 - dispersion), center_uv, center_depth).b;
    let refracted = vec3<f32>(red, base.g, blue);
    let sky = precip.ambient_color.rgb * 0.75 + precip.light_color.rgb * 0.18;
    let color = refracted * (1.0 - fresnel) + sky * fresnel;
    let alpha = clamp(coverage * gate * 0.95, 0.0, 0.95);
    return vec4<f32>(color, alpha);
}
"#;

/// Shared live precipitation render pipeline. Create one per device/format,
/// update weather from the scene, then call [`Self::draw`] in the existing
/// depth-tested transparent colour pass.
pub struct PrecipitationPass {
    snow_pipeline: wgpu::RenderPipeline,
    rain_pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl std::fmt::Debug for PrecipitationPass {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrecipitationPass")
            .field("snow_pipeline", &self.snow_pipeline)
            .field("rain_pipeline", &self.rain_pipeline)
            .field(
                "uniform_bytes",
                &std::mem::size_of::<PrecipitationUniforms>(),
            )
            .finish()
    }
}

impl PrecipitationPass {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shared precipitation shader"),
            source: wgpu::ShaderSource::Wgsl(PRECIPITATION_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shared precipitation uniform layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shared precipitation uniforms"),
            size: std::mem::size_of::<PrecipitationUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shared precipitation bind group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shared precipitation pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |label: &'static str, entry: &'static str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            snow_pipeline: pipeline("shared precipitation snow", "vs_snow"),
            rain_pipeline: pipeline("shared precipitation rain", "vs_rain"),
            uniform,
            bind_group,
        }
    }

    /// Upload the frame's weather snapshot and record both depth-tested draws.
    /// The render pass must already have a colour target and the destination
    /// depth bound; no depth write or scene-colour copy is performed here.
    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &PrecipitationFrame,
        weather: &PrecipitationWeather,
    ) -> PrecipitationCounts {
        self.draw_with_lens(queue, pass, frame, weather, None)
    }

    /// Variant used by a caller that also submits the near-drop lens pass.
    /// Eligible near-lens ids are removed from the ordinary streak draw so
    /// the lens is a partition of the same rain field, not a duplicate source.
    /// The caller must still invoke [`PrecipitationLensPass::draw`] for those
    /// ids. With `None` or a disabled/default settings value this is exactly
    /// the original streak path.
    pub fn draw_with_lens(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &PrecipitationFrame,
        weather: &PrecipitationWeather,
        lens: Option<&PrecipitationLensSettings>,
    ) -> PrecipitationCounts {
        let weather = weather.sanitized();
        let counts = weather.active_counts();
        if counts.total() == 0
            || !frame.is_finite()
            || frame.viewport[0] == 0
            || frame.viewport[1] == 0
        {
            return counts;
        }
        let uniforms = PrecipitationUniforms::new(frame, &weather, counts, lens);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms));
        pass.set_bind_group(0, &self.bind_group, &[]);
        if counts.snow > 0 {
            pass.set_pipeline(&self.snow_pipeline);
            pass.draw(0..6, 0..counts.snow);
        }
        if counts.rain > 0 {
            pass.set_pipeline(&self.rain_pipeline);
            pass.draw(0..6, 0..counts.rain);
        }
        counts
    }
}

/// The near-drop liquid-lens optical pass. It samples a resolved scene colour
/// source plus its depth, and must be called after that scene colour has been
/// resolved (never against the colour attachment it writes).
pub struct PrecipitationLensPass {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    scene_layout: wgpu::BindGroupLayout,
    scene_sampler: wgpu::Sampler,
}

impl std::fmt::Debug for PrecipitationLensPass {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrecipitationLensPass")
            .field(
                "uniform_bytes",
                &std::mem::size_of::<PrecipitationUniforms>(),
            )
            .finish()
    }
}

impl PrecipitationLensPass {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("near-drop liquid lens shader"),
            source: wgpu::ShaderSource::Wgsl(PRECIPITATION_LENS_WGSL.into()),
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near-drop liquid lens uniform layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }],
        });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near-drop liquid lens scene layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    count: None,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    count: None,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    count: None,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                },
            ],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("near-drop liquid lens uniforms"),
            size: std::mem::size_of::<PrecipitationUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("near-drop liquid lens uniform bind group"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near-drop liquid lens pipeline layout"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&scene_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("near-drop liquid lens"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_lens"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lens"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("near-drop liquid lens scene sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            pipeline,
            uniform,
            bind_group,
            scene_layout,
            scene_sampler,
        }
    }

    /// Submit the near-lens partition. `scene_color` must be a resolved
    /// colour texture (the live Rainline first slice uses the opaque target,
    /// so transparent water/falls are not in the refraction source).
    /// `scene_depth` is sampled to reject offset taps that land in front of
    /// the lens; the render pass must also bind the destination depth for the
    /// normal per-pixel occlusion test.
    ///
    /// Returns the number of candidate instances submitted (before the
    /// per-candidate diameter/motion gate and scene-depth test). A disabled or
    /// zero-strength configuration returns 0 and touches nothing.
    pub fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &PrecipitationFrame,
        weather: &PrecipitationWeather,
        settings: &PrecipitationLensSettings,
        scene_color: &wgpu::TextureView,
        scene_depth: &wgpu::TextureView,
    ) -> u32 {
        let weather = weather.sanitized();
        let settings = settings.sanitized();
        let counts = weather.active_counts();
        let candidates = settings.partition_count(counts);
        let submitted = settings.submitted_count(counts);
        if candidates == 0
            || submitted == 0
            || !frame.is_finite()
            || frame.viewport[0] == 0
            || frame.viewport[1] == 0
        {
            return 0;
        }
        let uniforms = PrecipitationUniforms::new(frame, &weather, counts, Some(&settings));
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms));
        let scene_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("near-drop liquid lens scene bind group"),
            layout: &self.scene_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scene_color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(scene_depth),
                },
            ],
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &scene_group, &[]);
        pass.set_pipeline(&self.pipeline);
        let first = settings.only_id.unwrap_or(0);
        pass.draw(0..6, first..first + submitted);
        submitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PerspectiveCamera3D, WgpuRenderDevice};
    use std::sync::mpsc;

    fn test_frame(viewport: [u32; 2]) -> PrecipitationFrame {
        let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 58.0, 16.0 / 9.0);
        camera.near = 0.12;
        camera.look_at(Vec3::new(0.0, 1.6, 0.0), Vec3::Y);
        PrecipitationFrame::from_perspective_camera(
            &camera,
            viewport,
            1.25,
            [0.95, 0.97, 1.0],
            [0.28, 0.32, 0.38],
            Vec3::new(-0.3, 0.8, 0.5),
        )
    }

    #[test]
    fn precipitation_shader_parses_and_validates_with_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(PRECIPITATION_WGSL)
            .expect("precipitation WGSL must parse");
        let _ = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("precipitation WGSL must validate");
    }

    #[test]
    fn snow_is_physical_size_not_the_old_35_mm_ribbon() {
        let mut min = f32::MAX;
        let mut max = 0.0_f32;
        let mut habits = [0_u32; 4];
        for id in 0..20_000 {
            let sample = snow_sample(id);
            min = min.min(sample.diameter_m);
            max = max.max(sample.diameter_m);
            assert!(
                sample.diameter_m >= SNOW_MIN_DIAMETER_M
                    && sample.diameter_m <= SNOW_MAX_DIAMETER_M,
                "diameter out of physical range for id {id}: {}",
                sample.diameter_m
            );
            assert!(
                sample.diameter_m < 0.035,
                "the old 35 mm white ribbon must not return (id {id})"
            );
            assert!((0.85..=2.05).contains(&sample.terminal_speed_mps));
            habits[sample.habit.id() as usize] += 1;
        }
        assert!(
            min < 0.001 && max > 0.008,
            "sample distribution must span fine crystals to aggregates"
        );
        assert!(
            habits.iter().all(|&count| count > 0),
            "all four habits must occur"
        );
        assert!(habits[SnowHabit::Dendrite.id() as usize] > habits[SnowHabit::Plate.id() as usize]);
    }

    #[test]
    fn snow_projection_and_lod_classes_are_diameter_driven() {
        let frame = test_frame([1440, 900]);
        let focal = frame.focal_pixels();
        assert!((focal - 900.0 * 0.5 / (58.0_f32.to_radians() * 0.5).tan()).abs() < 0.1);
        let near = projected_diameter_px(0.004, 1.0, focal);
        let far = projected_diameter_px(0.004, 10.0, focal);
        assert!(
            near > 3.0 && near < 4.0,
            "4 mm at 1 m should be roughly 3.9 px at 1080p; got {near}"
        );
        assert!(far < 0.6, "4 mm at 10 m should be subpixel; got {far}");
        assert_eq!(snow_pixel_class(1.24), SnowPixelClass::Splat);
        assert_eq!(snow_pixel_class(1.25), SnowPixelClass::Star);
        assert_eq!(snow_pixel_class(2.99), SnowPixelClass::Star);
        assert_eq!(snow_pixel_class(3.0), SnowPixelClass::Branch);
        assert_eq!(snow_pixel_class(9.99), SnowPixelClass::Branch);
        assert_eq!(snow_pixel_class(10.0), SnowPixelClass::Hero);
        assert_eq!(snow_pixel_class(f32::NAN), SnowPixelClass::Splat);
    }

    #[test]
    fn snow_wrap_positions_are_deterministic_and_near_shell_is_bounded() {
        let mut weather = PrecipitationWeather::snow(0.9);
        weather.wind_mps = [3.2, 0.0, -1.4];
        weather.max_snow_particles = 10_000;
        weather.snow_near_fraction = 0.12;
        weather.snow_near_extent_m = 4.0;
        weather.snow_extent_m = 24.0;
        let frame = test_frame([1440, 900]);
        let counts = weather.active_counts();
        assert!(counts.snow_near > 0 && counts.snow_near < counts.snow);
        for id in [0, 1, 17, 999, counts.snow - 1] {
            let a = snow_particle_position_m(id, &frame, &weather, counts).unwrap();
            let b = snow_particle_position_m(id, &frame, &weather, counts).unwrap();
            assert_eq!(a, b);
            let rel = Vec3::from_array(a) - frame.camera_position;
            let extent = if id < counts.snow_near {
                weather.snow_near_extent_m
            } else {
                weather.snow_extent_m
            };
            assert!(
                rel.length() <= extent * 3.0_f32.sqrt() * 0.5 + 1.0e-3,
                "id {id} escaped its wrap cube"
            );
            assert!(rel.is_finite());
        }
        assert!(snow_particle_position_m(counts.snow, &frame, &weather, counts).is_none());
    }

    #[test]
    fn snow_lod_shapes_keep_the_alpha_area_target() {
        // CPU mirror of the WGSL shape SDFs at 256². The shader applies these
        // gains; the integrated coverage must stay close to the splat area
        // across the star -> branch -> hero transitions.
        fn segment(p: (f32, f32), a: (f32, f32), b: (f32, f32), r: f32) -> f32 {
            let (px, py) = (p.0 - a.0, p.1 - a.1);
            let (bx, by) = (b.0 - a.0, b.1 - a.1);
            let t = ((px * bx + py * by) / (bx * bx + by * by).max(1.0e-9)).clamp(0.0, 1.0);
            ((px - bx * t).powi(2) + (py - by * t).powi(2)).sqrt() - r
        }
        fn sdf(q: (f32, f32), habit: SnowHabit, seed: f32, tier: u8) -> f32 {
            let r = (q.0 * q.0 + q.1 * q.1).sqrt();
            let a = q.1.atan2(q.0);
            match habit {
                SnowHabit::Plate => r - 0.55 * (0.86 + 0.14 * (3.0 * a).cos().abs().powf(0.8)),
                SnowHabit::Dendrite if tier == 0 => {
                    r - (0.16 + 0.52 * (3.0 * a).cos().abs().powf(0.7))
                }
                SnowHabit::Dendrite => {
                    let sector = std::f32::consts::PI / 3.0;
                    let folded = (a - (a / sector).round() * sector).abs();
                    let p = (r * folded.cos(), (r * folded.sin()).abs());
                    let mut d = segment(p, (0.0, 0.0), (0.93, 0.0), 0.05);
                    let k = 0.82 + 0.18 * seed;
                    for (x, len, radius) in [
                        (0.34, 0.28, 0.038),
                        (0.55, 0.22, 0.035),
                        (0.73, 0.16, 0.032),
                    ] {
                        let len = len * k;
                        d = d.min(segment(p, (x, 0.0), (x + len * 0.57, len * 0.82), radius));
                    }
                    if tier == 2 {
                        let len = 0.15 * k;
                        d = d.min(segment(
                            p,
                            (0.46, 0.0),
                            (0.46 + len * 0.57, len * 0.82),
                            0.028,
                        ));
                    }
                    d.min(r - 0.18)
                }
                SnowHabit::Needle => {
                    (((q.0 / 0.29).powi(2) + (q.1 / 0.94).powi(2)).sqrt() - 1.0) * 0.25
                }
                SnowHabit::Aggregate => {
                    let s = seed * 2.0 - 1.0;
                    let mut d = (q.0 * q.0 + q.1 * q.1).sqrt() - 0.36;
                    for (cx, cy, radius) in [
                        (0.12 + 0.16 * s, 0.24, 0.30),
                        (-0.25 - 0.06 * s, 0.10, 0.28),
                        (0.03, -0.27, 0.28),
                        (-0.14 + 0.08 * s, -0.15, 0.22),
                    ] {
                        d = d.min(((q.0 - cx).powi(2) + (q.1 - cy).powi(2)).sqrt() - radius);
                    }
                    d
                }
            }
        }
        fn gain(habit: SnowHabit, tier: u8) -> f32 {
            match habit {
                SnowHabit::Plate => 1.06,
                SnowHabit::Dendrite => match tier {
                    0 => 0.987,
                    1 => 0.923,
                    _ => 0.864,
                },
                SnowHabit::Needle => 1.073,
                SnowHabit::Aggregate => 1.245,
            }
        }
        let n = 256usize;
        for habit in [
            SnowHabit::Plate,
            SnowHabit::Dendrite,
            SnowHabit::Needle,
            SnowHabit::Aggregate,
        ] {
            for tier in 0..=2_u8 {
                let seed = 0.5;
                let mut hit = 0usize;
                for iy in 0..n {
                    for ix in 0..n {
                        let x = -1.0 + (ix as f32 + 0.5) * 2.0 / n as f32;
                        let y = -1.0 + (iy as f32 + 0.5) * 2.0 / n as f32;
                        if sdf((x, y), habit, seed, tier) < 0.0 {
                            hit += 1;
                        }
                    }
                }
                let coverage = hit as f32 / (n * n) as f32 * gain(habit, tier);
                assert!(
                    (coverage - SNOW_COVERAGE_TARGET).abs() <= 0.035,
                    "{habit:?} tier {tier} coverage {coverage:.3} missed target {SNOW_COVERAGE_TARGET}"
                );
            }
        }
        // The Gaussian splat's analytic integral over [-1,1]² is pi/k*(1-e^-k).
        let splat_area = std::f32::consts::PI / 3.2 * (1.0 - (-3.2_f32).exp()) / 4.0;
        assert!((splat_area - SNOW_COVERAGE_TARGET).abs() < 0.01);
    }

    #[test]
    fn rain_terminal_speeds_and_size_distribution_are_physical() {
        let expected = [
            (1.0, 4.03),
            (2.0, 6.49),
            (3.0, 8.06),
            (4.0, 8.83),
            (5.0, 9.09),
        ];
        for (mm, expected_speed) in expected {
            let speed = rain_terminal_speed_mps(mm);
            assert!(
                (speed - expected_speed).abs() < 0.15,
                "{mm} mm drop speed {speed} vs {expected_speed}"
            );
        }
        let mut min = f32::MAX;
        let mut max = 0.0_f32;
        let mut sum = 0.0_f32;
        for id in 0..20_000 {
            let sample = rain_sample(id);
            assert!((RAIN_MIN_DIAMETER_MM..=RAIN_MAX_DIAMETER_MM).contains(&sample.diameter_mm));
            assert!((2.0..=9.3).contains(&sample.terminal_speed_mps));
            min = min.min(sample.diameter_mm);
            max = max.max(sample.diameter_mm);
            sum += sample.diameter_mm;
        }
        assert!(
            min < 0.7 && max > 4.0,
            "drop-size sample must span the distribution"
        );
        assert!(
            (sum / 20_000.0) < 2.3,
            "distribution must be weighted toward small drops"
        );
    }

    #[test]
    fn active_counts_scale_both_populations_and_transition_safely() {
        let mut weather = PrecipitationWeather::default();
        assert_eq!(weather.active_counts().total(), 0);
        weather.snow_intensity = 0.5;
        weather.rain_intensity = 0.25;
        let half = weather.active_counts();
        assert!(half.snow > 0 && half.rain > 0 && half.total() <= half.snow + half.rain);
        assert!(half.draw_calls() == 2);
        weather.snow_intensity = 1.0;
        weather.rain_intensity = 1.0;
        let full = weather.active_counts();
        assert!(full.snow > half.snow && full.rain > half.rain);
        assert!(full.snow <= MAX_SNOW_PARTICLES && full.rain <= MAX_RAIN_PARTICLES);
        let edge = PrecipitationWeather {
            snow_intensity: f32::NAN,
            rain_intensity: -4.0,
            ..weather
        }
        .active_counts();
        assert_eq!(edge.total(), 0);
    }

    #[test]
    fn live_wgpu30_precipitation_pass_executes_on_hardware_or_skips() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        let Some(device) = render_device.device() else {
            eprintln!("skipping live precipitation GPU test: no wgpu adapter");
            return;
        };
        let queue = render_device.queue().expect("queue with device");
        let width = 256_u32;
        let height = 256_u32;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("precipitation validation colour"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("precipitation validation depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let pipelines = PrecipitationPass::new(
            device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Depth32Float,
        );
        let frame = test_frame([width, height]);
        let weather = PrecipitationWeather {
            snow_intensity: 1.0,
            snow_near_fraction: 0.35,
            snow_near_extent_m: 4.0,
            snow_extent_m: 12.0,
            max_snow_particles: 12_000,
            ..Default::default()
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("precipitation validation pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let counts = pipelines.draw(queue, &mut pass, &frame, &weather);
            assert!(counts.snow > 0);
        }
        let stride = (width * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("precipitation validation readback"),
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll");
        rx.recv().expect("map callback").expect("map result");
        let bytes = slice.get_mapped_range().expect("mapped range");
        let mut lit = 0usize;
        let mut brightest = 0u32;
        for row in bytes.chunks_exact(stride as usize).take(height as usize) {
            for pixel in row[..width as usize * 4].chunks_exact(4) {
                let sum = u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2]);
                brightest = brightest.max(sum);
                if sum > 70 {
                    lit += 1;
                }
            }
        }
        eprintln!("precipitation GPU validation: {lit} lit pixels, brightest sum {brightest}");
        if let Some(path) = std::env::var_os("PRECIP_GPU_PPM") {
            let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
            for row in bytes.chunks_exact(stride as usize).take(height as usize) {
                for pixel in row[..width as usize * 4].chunks_exact(4) {
                    ppm.extend_from_slice(&pixel[..3]);
                }
            }
            std::fs::write(path, ppm).expect("write precipitation GPU validation PPM");
        }
        drop(bytes);
        readback.unmap();
        assert!(
            lit > 0,
            "live snow pass rendered no visible pixels on the validation target"
        );
    }

    #[test]
    fn rain_lens_shader_parses_and_validates_with_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(PRECIPITATION_LENS_WGSL)
            .expect("rain lens WGSL must parse");
        let _ = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("rain lens WGSL must validate");
    }

    #[test]
    fn rain_lens_diameter_and_shutter_gates_are_continuous() {
        assert_eq!(rain_lens_size_gate_px(2.99), 0.0);
        let soft = rain_lens_size_gate_px(4.5);
        assert!(soft > 0.0 && soft < 1.0);
        assert_eq!(rain_lens_size_gate_px(6.0), 1.0);
        let mut previous = 0.0;
        for step in 0..=100 {
            let value = rain_lens_size_gate_px(3.0 + step as f32 * 0.04);
            assert!(value >= previous, "size gate must be monotone");
            previous = value;
        }
        let speed = rain_terminal_speed_mps(4.0);
        assert_eq!(rain_lens_motion_gate(4.0, speed, 1.0 / 48.0), 0.0);
        assert!(rain_lens_motion_gate(4.0, speed, 1.0 / 2000.0) > 0.5);
        assert!(rain_lens_motion_gate(4.0, speed, 1.0 / 4000.0) > 0.99);
        assert_eq!(rain_lens_motion_gate(f32::NAN, speed, 0.01), 0.0);
        // High-shutter capture is only legal because the shutter sanitizer
        // now accepts 1/2000 s. Default weather remains the 1/48 s streak.
        let mut high = PrecipitationWeather::rain(0.95);
        high.shutter_s = 1.0 / 2000.0;
        assert!((high.sanitized().shutter_s - 1.0 / 2000.0).abs() < 1.0e-7);
        assert_eq!(PrecipitationWeather::default().shutter_s, 1.0 / 48.0);
        // The default lens configuration must upload the exact same
        // streak-path uniform bytes as no lens at all.
        let frame = test_frame([1440, 900]);
        let counts = high.active_counts();
        assert_eq!(
            PrecipitationUniforms::new(&frame, &high, counts, None),
            PrecipitationUniforms::new(
                &frame,
                &high,
                counts,
                Some(&PrecipitationLensSettings::default()),
            ),
        );
    }

    #[test]
    fn rain_lens_candidates_are_deterministic_same_field_and_gated() {
        let frame = test_frame([1440, 900]);
        let weather = PrecipitationWeather {
            rain_intensity: 0.95,
            shutter_s: 1.0 / 2000.0,
            wind_mps: [3.8, 0.0, 1.75],
            ..Default::default()
        };
        let settings = PrecipitationLensSettings {
            enabled: true,
            candidate_count: 1024,
            strength: 1.0,
            near_min_m: 0.3,
            near_max_m: 2.0,
            only_id: None,
        };
        let a = rain_lens_candidates(&frame, &weather, &settings);
        let b = rain_lens_candidates(&frame, &weather, &settings);
        assert_eq!(a, b, "candidate selection must be deterministic");
        assert!(
            !a.is_empty(),
            "high shutter must produce at least one lens candidate"
        );
        let focused = PrecipitationLensSettings {
            only_id: Some(a[0].id),
            ..settings
        };
        let focused_candidates = rain_lens_candidates(&frame, &weather, &focused);
        assert_eq!(focused_candidates.len(), 1);
        assert_eq!(focused_candidates[0].id, a[0].id);
        assert_eq!(focused.submitted_count(weather.active_counts()), 1);
        for candidate in &a {
            assert!(candidate.id < settings.candidate_count);
            assert_eq!(candidate.diameter_mm, rain_sample(candidate.id).diameter_mm);
            assert!(candidate.gate > 0.001);
            assert!(candidate.diameter_px >= RAIN_LENS_MIN_DIAMETER_PX);
            assert!(candidate.smear_diameters <= RAIN_LENS_MAX_SMEAR_DIAMETERS);
            assert!(candidate.screen_uv.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(candidate.distance_m >= 0.3 && candidate.distance_m <= 2.0);
        }
        let mut slow = weather;
        slow.shutter_s = 1.0 / 48.0;
        assert!(
            rain_lens_candidates(&frame, &slow, &settings).is_empty(),
            "the default 1/48 s shutter must close the lens gate"
        );
        let default = PrecipitationLensSettings::default();
        assert!(default.partition_count(weather.active_counts()) == 0);
        assert!(rain_lens_candidates(&frame, &weather, &default).is_empty());
        assert_eq!(settings.partition_count(weather.active_counts()), 1024);
    }

    #[test]
    fn live_wgpu30_rain_lens_pass_executes_on_hardware_or_skips() {
        let render_device = WgpuRenderDevice::new_or_fallback();
        let Some(device) = render_device.device() else {
            eprintln!("skipping live rain-lens GPU test: no wgpu adapter");
            return;
        };
        let queue = render_device.queue().expect("queue with device");
        let width = 512_u32;
        let height = 512_u32;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain lens validation colour"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let render_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain lens validation depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let scene_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain lens validation scene depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain lens validation resolved scene"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut pixels = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let index = ((y * width + x) * 4) as usize;
                let bright = ((x / 32) + (y / 32)) % 2 == 0;
                pixels[index] = if bright { 210 } else { 25 };
                pixels[index + 1] = if bright { 170 } else { 50 };
                pixels[index + 2] = if bright { 110 } else { 90 };
                pixels[index + 3] = 255;
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &scene,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.0), 30.0, 1.0);
        camera.near = 0.12;
        camera.look_at(Vec3::new(0.0, 1.6, 0.0), Vec3::Y);
        let frame = PrecipitationFrame::from_perspective_camera(
            &camera,
            [width, height],
            1.25,
            [0.95, 0.97, 1.0],
            [0.28, 0.32, 0.38],
            Vec3::new(-0.3, 0.8, 0.5),
        );
        let weather = PrecipitationWeather {
            rain_intensity: 1.0,
            shutter_s: 1.0 / 2000.0,
            ..Default::default()
        };
        let settings = PrecipitationLensSettings {
            enabled: true,
            candidate_count: 1024,
            strength: 1.0,
            near_min_m: 0.3,
            near_max_m: 1.0,
            only_id: None,
        };
        let expected = rain_lens_candidates(&frame, &weather, &settings);
        eprintln!(
            "rain lens GPU validation: {} gated candidate(s)",
            expected.len()
        );
        assert!(!expected.is_empty());
        let lens = PrecipitationLensPass::new(
            device,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Depth32Float,
        );
        let color_view = color.create_view(&Default::default());
        let depth_view = render_depth.create_view(&Default::default());
        let scene_view = scene.create_view(&Default::default());
        let scene_depth_view = scene_depth.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rain lens validation pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let submitted = lens.draw(
                device,
                queue,
                &mut pass,
                &frame,
                &weather,
                &settings,
                &scene_view,
                &scene_depth_view,
            );
            assert!(submitted > 0);
            assert_eq!(
                lens.draw(
                    device,
                    queue,
                    &mut pass,
                    &frame,
                    &weather,
                    &PrecipitationLensSettings::default(),
                    &scene_view,
                    &scene_depth_view,
                ),
                0
            );
        }
        let stride = (width * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain lens validation readback"),
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll");
        rx.recv().expect("map callback").expect("map result");
        let bytes = slice.get_mapped_range().expect("mapped range");
        let mut lit = 0_usize;
        let mut brightest = 0_u32;
        for row in bytes.chunks_exact(stride as usize).take(height as usize) {
            for pixel in row[..width as usize * 4].chunks_exact(4) {
                let sum = u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2]);
                brightest = brightest.max(sum);
                if sum > 70 {
                    lit += 1;
                }
            }
        }
        eprintln!("rain lens GPU validation: {lit} lit pixels, brightest sum {brightest}");
        drop(bytes);
        readback.unmap();
        assert!(
            lit > 0,
            "live rain-lens pass rendered no visible pixels on the validation target"
        );
    }
}
