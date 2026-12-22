// SPDX-License-Identifier: MPL-2.0
//! Mediterranean weather controller, street-crown & cloggable storm drainage field,
//! deterministic rain particle emitter, and 57-site procedural waterfall cascade system
//! for the 6 km × 6 km Athenaion Aegean Open World.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};

use crate::types::{MAT_WATER_FOUNTAIN, WORLD_HALF_M, WorldVertex};
use crate::world_gen::{AegeanTerrain, hash2, hash3, noise2, smoothstep};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn exp_approach(current: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let alpha = 1.0 - (-rate * dt.max(0.0)).exp();
    lerp(current, target, alpha.clamp(0.0, 1.0))
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

// ---------------------------------------------------------------------------
// 1. WeatherController & WeatherUniforms
// ---------------------------------------------------------------------------

/// Cycleable Mediterranean weather presets for the Aegean open world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherPreset {
    /// Crisp Aegean midday sun, dry stone, light sea breeze.
    AegeanSun,
    /// Warm Mediterranean golden-hour haze with moderate atmospheric scattering.
    GoldenHaze,
    /// Heavy Aegean squall: downpour, gusting wind, wet streets, and lightning bolts.
    AegeanStorm,
    /// Clearing post-rain sunset: residual puddles, wet reflections, warm low sun.
    PostRainSunset,
}

impl WeatherPreset {
    /// Ordered list of presets cycled by pressing `N` or automatic progression.
    pub const ALL: [WeatherPreset; 4] = [
        WeatherPreset::AegeanSun,
        WeatherPreset::GoldenHaze,
        WeatherPreset::AegeanStorm,
        WeatherPreset::PostRainSunset,
    ];

    /// Human-readable label for HUD / telemetry.
    pub fn label(self) -> &'static str {
        match self {
            WeatherPreset::AegeanSun => "Aegean Sun",
            WeatherPreset::GoldenHaze => "Golden Haze",
            WeatherPreset::AegeanStorm => "Aegean Storm",
            WeatherPreset::PostRainSunset => "Post-Rain Sunset",
        }
    }

    /// Next preset in the cycle (`N` key).
    pub fn next(self) -> Self {
        match self {
            WeatherPreset::AegeanSun => WeatherPreset::GoldenHaze,
            WeatherPreset::GoldenHaze => WeatherPreset::AegeanStorm,
            WeatherPreset::AegeanStorm => WeatherPreset::PostRainSunset,
            WeatherPreset::PostRainSunset => WeatherPreset::AegeanSun,
        }
    }

    /// Target meteorological parameters for this preset.
    fn target(self) -> WeatherTargets {
        match self {
            WeatherPreset::AegeanSun => WeatherTargets {
                rain_intensity: 0.0,
                wetness: 0.0,
                puddle_level: 0.0,
                wind_vec: [2.8, -1.6],
                cloud_coverage: 0.14,
                fog_density: 0.00028,
                sun_warmth: 0.96,
                sun_dimming: 0.0,
                sunset_glow: 0.08,
            },
            WeatherPreset::GoldenHaze => WeatherTargets {
                rain_intensity: 0.0,
                wetness: 0.04,
                puddle_level: 0.0,
                wind_vec: [4.2, -2.4],
                cloud_coverage: 0.36,
                fog_density: 0.00072,
                sun_warmth: 1.0,
                sun_dimming: 0.18,
                sunset_glow: 0.45,
            },
            WeatherPreset::AegeanStorm => WeatherTargets {
                rain_intensity: 1.0,
                wetness: 1.0,
                puddle_level: 0.92,
                wind_vec: [12.5, -8.0],
                cloud_coverage: 0.94,
                fog_density: 0.00185,
                sun_warmth: 0.55,
                sun_dimming: 0.72,
                sunset_glow: 0.05,
            },
            WeatherPreset::PostRainSunset => WeatherTargets {
                rain_intensity: 0.05,
                wetness: 0.86,
                puddle_level: 0.68,
                wind_vec: [3.6, -1.2],
                cloud_coverage: 0.48,
                fog_density: 0.00095,
                sun_warmth: 1.0,
                sun_dimming: 0.25,
                sunset_glow: 0.92,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WeatherTargets {
    rain_intensity: f32,
    wetness: f32,
    puddle_level: f32,
    wind_vec: [f32; 2],
    cloud_coverage: f32,
    fog_density: f32,
    sun_warmth: f32,
    sun_dimming: f32,
    sunset_glow: f32,
}

/// GPU-ready POD uniform block (`#[repr(C)]`, 48 bytes, 16-byte aligned) for `world.wgsl` / `grade.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WeatherUniforms {
    /// `[rain_intensity, wetness, puddle_level, cloud_coverage]`
    pub weather_a: [f32; 4],
    /// `[wind_x, wind_z, fog_density, lightning_flash]`
    pub weather_b: [f32; 4],
    /// `[sun_warmth, sun_dimming, sunset_glow, time_sec]`
    pub sky_tint: [f32; 4],
}

/// Smoothly interpolated Mediterranean weather state machine.
#[derive(Debug, Clone)]
pub struct WeatherController {
    pub preset: WeatherPreset,
    pub auto_cycle: bool,
    pub cycle_period_sec: f32,
    pub rain_intensity: f32,
    pub wetness: f32,
    pub puddle_level: f32,
    pub wind_vec: [f32; 2],
    pub cloud_coverage: f32,
    pub fog_density: f32,
    pub lightning_flash: f32,
    pub sun_warmth: f32,
    pub sun_dimming: f32,
    pub sunset_glow: f32,
    elapsed_sec: f32,
    preset_timer_sec: f32,
    next_bolt_sec: f32,
    bolt_index: i32,
}

impl Default for WeatherController {
    fn default() -> Self {
        Self::new(WeatherPreset::AegeanSun)
    }
}

impl WeatherController {
    /// Creates a new `WeatherController` initialized immediately to `preset`.
    pub fn new(preset: WeatherPreset) -> Self {
        let t = preset.target();
        Self {
            preset,
            auto_cycle: false,
            cycle_period_sec: 90.0,
            rain_intensity: t.rain_intensity,
            wetness: t.wetness,
            puddle_level: t.puddle_level,
            wind_vec: t.wind_vec,
            cloud_coverage: t.cloud_coverage,
            fog_density: t.fog_density,
            lightning_flash: 0.0,
            sun_warmth: t.sun_warmth,
            sun_dimming: t.sun_dimming,
            sunset_glow: t.sunset_glow,
            elapsed_sec: 0.0,
            preset_timer_sec: 0.0,
            next_bolt_sec: 4.5,
            bolt_index: 0,
        }
    }

    /// Sets the target preset (smoothly interpolated on subsequent [`Self::update`] calls).
    pub fn set_preset(&mut self, preset: WeatherPreset) {
        if self.preset != preset {
            self.preset = preset;
            self.preset_timer_sec = 0.0;
        }
    }

    /// Cycles to the next Mediterranean weather preset (bound to `N` key).
    pub fn cycle_next(&mut self) -> WeatherPreset {
        let next = self.preset.next();
        self.set_preset(next);
        next
    }

    /// Enables or disables automatic slow weather progression.
    pub fn set_auto_cycle(&mut self, enabled: bool, period_sec: f32) {
        self.auto_cycle = enabled;
        self.cycle_period_sec = period_sec.max(5.0);
    }

    /// Advances weather interpolation, optional auto-progression, and storm lightning.
    pub fn update(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.0, 0.25);
        self.elapsed_sec += dt;
        self.preset_timer_sec += dt;

        if self.auto_cycle && self.preset_timer_sec >= self.cycle_period_sec {
            self.cycle_next();
        }

        let target = self.preset.target();

        // Rain & clouds respond faster than ground wetness & puddle evaporation.
        self.rain_intensity = exp_approach(self.rain_intensity, target.rain_intensity, 0.85, dt);
        self.cloud_coverage = exp_approach(self.cloud_coverage, target.cloud_coverage, 0.55, dt);
        self.fog_density = exp_approach(self.fog_density, target.fog_density, 0.65, dt);
        self.wind_vec[0] = exp_approach(self.wind_vec[0], target.wind_vec[0], 0.70, dt);
        self.wind_vec[1] = exp_approach(self.wind_vec[1], target.wind_vec[1], 0.70, dt);
        self.sun_warmth = exp_approach(self.sun_warmth, target.sun_warmth, 0.60, dt);
        self.sun_dimming = exp_approach(self.sun_dimming, target.sun_dimming, 0.60, dt);
        self.sunset_glow = exp_approach(self.sunset_glow, target.sunset_glow, 0.55, dt);

        // Wetness & puddles accumulate quickly in rain, dry slowly afterward.
        let wet_rate = if target.wetness > self.wetness {
            0.45
        } else {
            0.14
        };
        let puddle_rate = if target.puddle_level > self.puddle_level {
            0.32
        } else {
            0.09
        };
        self.wetness = exp_approach(self.wetness, target.wetness, wet_rate, dt);
        self.puddle_level = exp_approach(self.puddle_level, target.puddle_level, puddle_rate, dt);

        // Deterministic lightning bolt envelope during heavy storm conditions.
        self.lightning_flash = (self.lightning_flash * (-7.5 * dt).exp()).clamp(0.0, 1.0);
        if self.rain_intensity > 0.55 {
            if self.elapsed_sec >= self.next_bolt_sec {
                self.lightning_flash = 0.85 + 0.15 * hash2(self.bolt_index, 17, 0x51A7_B017);
                self.bolt_index = self.bolt_index.wrapping_add(1);
                let interval = 4.0 + 7.5 * hash2(self.bolt_index, 41, 0x51A7_B017);
                self.next_bolt_sec = self.elapsed_sec + interval;
            }
        } else if self.next_bolt_sec < self.elapsed_sec {
            self.next_bolt_sec = self.elapsed_sec + 3.5;
        }
    }

    /// Packs current weather state into a GPU-ready [`WeatherUniforms`] struct.
    pub fn uniforms(&self) -> WeatherUniforms {
        WeatherUniforms {
            weather_a: [
                self.rain_intensity.clamp(0.0, 1.0),
                self.wetness.clamp(0.0, 1.0),
                self.puddle_level.clamp(0.0, 1.0),
                self.cloud_coverage.clamp(0.0, 1.0),
            ],
            weather_b: [
                self.wind_vec[0],
                self.wind_vec[1],
                self.fog_density.max(0.0),
                self.lightning_flash.clamp(0.0, 1.0),
            ],
            sky_tint: [
                self.sun_warmth,
                self.sun_dimming,
                self.sunset_glow,
                self.elapsed_sec,
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Stateless Deterministic RainParticleEmitter
// ---------------------------------------------------------------------------

/// A single slanted rain streak in world space.
#[derive(Debug, Clone, Copy)]
pub struct RainStreak {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub alpha: f32,
    pub thickness: f32,
}

/// A ground or water surface raindrop splash ring/burst.
#[derive(Debug, Clone, Copy)]
pub struct RainSplash {
    pub pos: [f32; 3],
    pub radius: f32,
    pub alpha: f32,
    pub on_water: bool,
}

/// Output batch from [`RainParticleEmitter::emit`].
#[derive(Debug, Clone, Default)]
pub struct RainParticleBatch {
    pub streaks: Vec<RainStreak>,
    pub splashes: Vec<RainSplash>,
}

/// Stateless, deterministic rain streak & splash emitter around the active camera.
#[derive(Debug, Clone, Copy)]
pub struct RainParticleEmitter {
    /// Horizontal spawn radius around the camera (meters).
    pub radius_m: f32,
    /// Vertical column height above ground/camera (meters).
    pub height_m: f32,
    /// Maximum streak count at `rain_intensity == 1.0`.
    pub max_streaks: usize,
    /// Maximum surface splash count at `rain_intensity == 1.0`.
    pub max_splashes: usize,
    /// Base downward fall speed (m/s).
    pub fall_speed_mps: f32,
}

impl Default for RainParticleEmitter {
    fn default() -> Self {
        Self {
            radius_m: 34.0,
            height_m: 22.0,
            max_streaks: 640,
            max_splashes: 192,
            fall_speed_mps: 16.5,
        }
    }
}

impl RainParticleEmitter {
    /// Emits deterministic rain streaks and ground/water splash bursts around `camera_pos`.
    pub fn emit(
        &self,
        camera_pos: [f32; 3],
        weather: &WeatherController,
        terrain: &AegeanTerrain,
        time_sec: f32,
    ) -> RainParticleBatch {
        self.emit_with_height(camera_pos, weather, time_sec, |x, z| {
            let h = terrain.height_at(x, z);
            (h.max(0.0), h <= 0.05)
        })
    }

    /// Emits deterministic rain streaks and splashes using a caller-supplied `(surface_y, is_water)` sampler.
    pub fn emit_with_height<F>(
        &self,
        camera_pos: [f32; 3],
        weather: &WeatherController,
        time_sec: f32,
        surface_fn: F,
    ) -> RainParticleBatch
    where
        F: Fn(f32, f32) -> (f32, bool),
    {
        let intensity = weather.rain_intensity.clamp(0.0, 1.0);
        if intensity <= 0.005 {
            return RainParticleBatch::default();
        }

        let streak_count = ((self.max_streaks as f32) * intensity).round() as usize;
        let splash_count = ((self.max_splashes as f32) * intensity).round() as usize;
        let mut streaks = Vec::with_capacity(streak_count);
        let mut splashes = Vec::with_capacity(splash_count);

        let wind_x = weather.wind_vec[0];
        let wind_z = weather.wind_vec[1];
        let cell_size = 4.0_f32;
        let base_gx = (camera_pos[0] / cell_size).floor() as i32;
        let base_gz = (camera_pos[2] / cell_size).floor() as i32;

        for i in 0..streak_count {
            let idx = i as i32;
            let r0 = hash3(base_gx, idx, base_gz, 0xA11_0001);
            let r1 = hash3(base_gx, idx, base_gz, 0xA11_0002);
            let r2 = hash3(base_gx, idx, base_gz, 0xA11_0003);
            let r3 = hash3(base_gx, idx, base_gz, 0xA11_0004);

            let angle = r0 * std::f32::consts::TAU;
            let radial = r1.sqrt() * self.radius_m;
            let wx = camera_pos[0] + angle.cos() * radial;
            let wz = camera_pos[2] + angle.sin() * radial;

            let (ground_y, _) = surface_fn(wx, wz);
            let base_y = ground_y.max(camera_pos[1] - self.height_m * 0.4);
            let speed = self.fall_speed_mps * (0.85 + 0.30 * r3);
            let phase = (r2 + time_sec * speed / self.height_m).rem_euclid(1.0);
            let y_top = base_y + (1.0 - phase) * self.height_m;
            let streak_len = (0.55 + 0.45 * intensity) * (0.8 + 0.4 * r3);
            let dt_streak = streak_len / speed;

            let start = [wx, y_top, wz];
            let end = [
                (wx + wind_x * dt_streak)
                    .clamp(camera_pos[0] - self.radius_m, camera_pos[0] + self.radius_m),
                (y_top - streak_len).max(ground_y),
                (wz + wind_z * dt_streak)
                    .clamp(camera_pos[2] - self.radius_m, camera_pos[2] + self.radius_m),
            ];

            let dist_fade = (1.0 - (radial / self.radius_m).powi(2)).clamp(0.0, 1.0);
            streaks.push(RainStreak {
                start,
                end,
                alpha: (0.28 + 0.52 * intensity) * dist_fade,
                thickness: 0.014 + 0.012 * intensity,
            });
        }

        let splash_period = 0.38_f32;
        for i in 0..splash_count {
            let idx = i as i32;
            let phase_offset = hash2(idx, 91, 0x591A_5401);
            let life = (time_sec / splash_period + phase_offset).rem_euclid(1.0);
            let cycle = (time_sec / splash_period + phase_offset).floor() as i32;

            let r0 = hash3(idx, cycle, base_gx, 0x591A_5402);
            let r1 = hash3(idx, cycle, base_gz, 0x591A_5403);
            let angle = r0 * std::f32::consts::TAU;
            let radial = r1.sqrt() * (self.radius_m * 0.78);
            let sx = camera_pos[0] + angle.cos() * radial;
            let sz = camera_pos[2] + angle.sin() * radial;

            let (surface_y, on_water) = surface_fn(sx, sz);
            let radius = (0.06 + 0.24 * life) * (if on_water { 1.35 } else { 0.85 });
            let alpha = (1.0 - life).powi(2) * (0.35 + 0.45 * intensity);

            splashes.push(RainSplash {
                pos: [sx, surface_y + 0.015, sz],
                radius,
                alpha,
                on_water,
            });
        }

        RainParticleBatch { streaks, splashes }
    }
}

// ---------------------------------------------------------------------------
// 3. StormDrainageField (Street Crown, Gutters & Cloggable Storm Grates)
// ---------------------------------------------------------------------------

/// A finite-capacity roadside storm drain grate that can become partially or fully clogged.
#[derive(Debug, Clone, Copy)]
pub struct StormGrate {
    pub id: usize,
    pub x: f32,
    pub z: f32,
    /// Maximum drainage capacity (mm·m²/s equivalent runoff rate) when clean.
    pub grate_capacity: f32,
    /// Clogging fraction in `[0.0, 1.0]` (`0.0` = clear, `1.0` = completely blocked).
    pub clog_factor: f32,
}

impl StormGrate {
    /// Effective remaining drainage capacity after clogging.
    #[inline]
    pub fn effective_capacity(&self) -> f32 {
        self.grate_capacity * (1.0 - self.clog_factor.clamp(0.0, 1.0))
    }
}

/// Street-crown & roadside gutter heightfield + finite-capacity cloggable storm grates.
///
/// Computes exact `water_film_mm(x, z)` and `puddle_mask(x, z)` for both 4-wheel
/// hydroplaning physics and analytical wet-pavement shader reflections.
#[derive(Debug, Clone)]
pub struct StormDrainageField {
    /// Registered storm grates along roads and alleys.
    pub grates: Vec<StormGrate>,
    /// Default grate capacity when evaluating procedural grates off-registry.
    pub default_grate_capacity: f32,
    /// Global baseline clog factor applied to procedural grates (`0.0..=1.0`).
    pub global_clog_factor: f32,
    /// Half-width of a standard paved street crown (meters).
    pub street_half_width_m: f32,
}

impl Default for StormDrainageField {
    fn default() -> Self {
        Self::new_procedural(12.0, 0.12)
    }
}

impl StormDrainageField {
    /// Creates a procedural drainage field with default grate capacity and baseline clog.
    pub fn new_procedural(default_grate_capacity: f32, global_clog_factor: f32) -> Self {
        Self {
            grates: Vec::new(),
            default_grate_capacity: default_grate_capacity.max(0.5),
            global_clog_factor: global_clog_factor.clamp(0.0, 1.0),
            street_half_width_m: 6.5,
        }
    }

    /// Populates storm grates periodically along the coastal ring highway from `terrain`.
    pub fn from_terrain(terrain: &AegeanTerrain, grate_spacing_m: f32) -> Self {
        let mut field = Self::default();
        let hw_len = terrain.highway_length_m().max(100.0);
        let count = (hw_len / grate_spacing_m.max(15.0)).round() as usize;
        let count = count.clamp(8, 256);

        for i in 0..count {
            let t = i as f32 / count as f32;
            let (pos, yaw) = terrain.coastal_highway_point(t);
            // Place grate in the right-hand roadside gutter (`+5.8 m` lateral).
            let right_x = yaw.cos();
            let right_z = -yaw.sin();
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let gx = pos[0] + right_x * 5.8 * side;
            let gz = pos[2] + right_z * 5.8 * side;
            let clog = 0.08 + 0.32 * hash2(i as i32, 7, 0xD4A1_0001);
            field.grates.push(StormGrate {
                id: i,
                x: gx,
                z: gz,
                grate_capacity: field.default_grate_capacity,
                clog_factor: clog,
            });
        }
        field
    }

    /// Sets the `clog_factor` (`0.0..=1.0`) for a specific grate by index.
    pub fn set_grate_clog(&mut self, id: usize, clog_factor: f32) {
        if let Some(g) = self.grates.get_mut(id) {
            g.clog_factor = clog_factor.clamp(0.0, 1.0);
        }
    }

    /// Sets `clog_factor` (`0.0..=1.0`) across all registered grates and the global fallback.
    pub fn set_global_clog(&mut self, clog_factor: f32) {
        let c = clog_factor.clamp(0.0, 1.0);
        self.global_clog_factor = c;
        for g in &mut self.grates {
            g.clog_factor = c;
        }
    }

    /// Street-crown & gutter elevation offset in meters relative to road centerline (`0.0` at curb).
    ///
    /// Positive at the crowned center (`+0.012 m`), dipping into longitudinal wheel ruts and
    /// a recessed roadside gutter channel near the curb (`road_sdf` in `[-1.2, 0.0]`).
    pub fn crown_and_gutter_offset_m(&self, road_sdf: f32, x: f32, z: f32) -> f32 {
        let d = (self.street_half_width_m + road_sdf).clamp(0.0, self.street_half_width_m + 2.0);
        let norm_d = (d / self.street_half_width_m).clamp(0.0, 1.25);

        // Parabolic street crown (+12 mm at center, falling to 0 at curb).
        let crown = 0.012 * (1.0 - norm_d.powf(1.62));

        // Paired longitudinal wheel ruts (~2.5 m from centerline).
        let track = (d - 2.49).abs();
        let rut = -0.0055 * (1.0 - smoothstep(0.05, 0.45, (track - 0.85).abs()));

        // Roadside gutter depression right inside the curb (`road_sdf ∈ [-1.1, 0.15]`).
        let gutter_t =
            smoothstep(-1.25, -0.55, road_sdf) * (1.0 - smoothstep(-0.15, 0.25, road_sdf));
        let gutter = -0.018 * gutter_t;

        // Micro-relief subgrade settlement (deterministic, cm-scale).
        let micro = 0.0045 * noise2(x * 0.14, z * 0.14, 0x7A7E_0001)
            + 0.0025 * noise2(x * 0.45, z * 0.45, 0x7A7E_0002);

        crown + rut + gutter + micro
    }

    /// Evaluates nearest storm grate capacity and distance at `(x, z)`.
    fn local_grate_state(&self, x: f32, z: f32) -> (f32, f32, f32) {
        if !self.grates.is_empty() {
            let mut best_d2 = f32::MAX;
            let mut best = self.grates[0];
            for &g in &self.grates {
                let dx = x - g.x;
                let dz = z - g.z;
                let d2 = dx * dx + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = g;
                }
            }
            return (best_d2.sqrt(), best.grate_capacity, best.clog_factor);
        }

        // Procedural fallback grate grid every 40 m.
        let gx = (x / 40.0).round() * 40.0;
        let gz = (z / 40.0).round() * 40.0;
        let dist = ((x - gx) * (x - gx) + (z - gz) * (z - gz)).sqrt();
        (dist, self.default_grate_capacity, self.global_clog_factor)
    }

    /// Computes exact surface water film depth in **millimeters** at `(x, z)` using `terrain` and `weather`.
    pub fn water_film_mm(
        &self,
        x: f32,
        z: f32,
        terrain: &AegeanTerrain,
        weather: &WeatherController,
    ) -> f32 {
        if terrain.height_at(x, z) <= 0.0 {
            return 25.0; // Sea / lagoon surface
        }
        let road_sdf = terrain.road_sdf(x, z);
        self.water_film_mm_at_road_dist(
            road_sdf,
            x,
            z,
            weather.rain_intensity,
            weather.puddle_level,
        )
    }

    /// Computes water film depth (mm) given `road_sdf` (`<= 0` on asphalt, `> 0` off-road).
    pub fn water_film_mm_at_road_dist(
        &self,
        road_sdf: f32,
        x: f32,
        z: f32,
        rain_intensity: f32,
        puddle_level: f32,
    ) -> f32 {
        let rain = rain_intensity.clamp(0.0, 1.0);
        let puddle = puddle_level.clamp(0.0, 1.0);
        if rain <= 0.001 && puddle <= 0.001 {
            return 0.0;
        }

        let offset_m = self.crown_and_gutter_offset_m(road_sdf, x, z);
        // Depressions (negative offset) collect water; crowned centers shed it.
        let basin_depth_mm = (-offset_m * 1000.0).max(0.0);

        // Runoff inflow (mm·m²/s equivalent) vs finite grate capacity.
        let (grate_dist_m, grate_cap, clog) = self.local_grate_state(x, z);
        let effective_cap = grate_cap * (1.0 - clog.clamp(0.0, 1.0));
        let inflow = rain * 11.5 + puddle * 3.5;
        let overflow = (inflow - effective_cap).max(0.0);

        // Grate backup spreads out from the gutter/grate along the street.
        let gutter_prox = 1.0 - smoothstep(0.0, 5.5, (road_sdf + 0.4).abs());
        let grate_prox = 1.0 - smoothstep(2.0, 32.0, grate_dist_m);
        let backup_mm = overflow * (0.65 + 1.15 * gutter_prox) * (0.45 + 0.55 * grate_prox);

        // Thin sheet flow on asphalt during active rain + pooled water in ruts/depressions.
        let on_road = 1.0 - smoothstep(0.0, 2.5, road_sdf);
        let sheet_mm = rain * (0.45 + 0.55 * on_road);
        let pooled_mm = basin_depth_mm * (0.20 * rain + 0.80 * puddle);

        (sheet_mm + pooled_mm + backup_mm).clamp(0.0, 30.0)
    }

    /// Normalized puddle reflection mask in `[0.0, 1.0]` for `world.wgsl` wet-surface shading.
    pub fn puddle_mask(
        &self,
        x: f32,
        z: f32,
        terrain: &AegeanTerrain,
        weather: &WeatherController,
    ) -> f32 {
        let film_mm = self.water_film_mm(x, z, terrain, weather);
        Self::film_mm_to_puddle_mask(film_mm, weather.wetness)
    }

    /// Converts water film thickness (mm) + ambient surface wetness into a `[0.0, 1.0]` puddle mask.
    #[inline]
    pub fn film_mm_to_puddle_mask(film_mm: f32, wetness: f32) -> f32 {
        let pool = smoothstep(0.6, 4.8, film_mm);
        (pool.max(wetness.clamp(0.0, 1.0) * 0.25)).clamp(0.0, 1.0)
    }

    /// Evaluates per-wheel hydroplaning intensity `[0.0, 1.0]` at 4 world-space `[x, z]` tire contact points.
    pub fn wheel_hydroplane_factors(
        &self,
        wheel_xz: [[f32; 2]; 4],
        speed_mps: f32,
        terrain: &AegeanTerrain,
        weather: &WeatherController,
    ) -> [f32; 4] {
        let speed_factor = smoothstep(8.0, 34.0, speed_mps.abs());
        let mut out = [0.0_f32; 4];
        for (i, &[wx, wz]) in wheel_xz.iter().enumerate() {
            let film_mm = self.water_film_mm(wx, wz, terrain, weather);
            let depth_factor = smoothstep(1.2, 9.5, film_mm);
            out[i] = (depth_factor * speed_factor).clamp(0.0, 1.0);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 4. WaterfallCascadeSystem (57 Procedural Sites)
// ---------------------------------------------------------------------------

/// Total number of procedural waterfall sites across the 6 km × 6 km island.
pub const WATERFALL_SITE_COUNT: usize = 57;

/// Geological / architectural category for each waterfall cascade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaterfallCategory {
    /// Sheer limestone drops around the Acropolis massif.
    AcropolisCliff,
    /// High-altitude cascades in the Mount Parnassus northern gorge.
    MountainGorge,
    /// Roman/Hellenistic stone aqueduct overflow spillways.
    AqueductSpillway,
    /// Dramatic coastal cliff & sea-cave plunges into the Aegean.
    CoastalSeaCave,
}

/// Descriptor for a single procedural waterfall site.
#[derive(Debug, Clone, Copy)]
pub struct WaterfallSite {
    pub id: u16,
    pub category: WaterfallCategory,
    pub top_pos: [f32; 3],
    pub bottom_pos: [f32; 3],
    pub width_m: f32,
    pub flow_rate: f32,
    pub plunge_radius: f32,
    pub seed: u32,
}

impl WaterfallSite {
    /// Vertical drop height in meters.
    #[inline]
    pub fn drop_height_m(&self) -> f32 {
        (self.top_pos[1] - self.bottom_pos[1]).max(0.0)
    }
}

/// Plunge-pool mist & spray particle emitted at the base of active waterfalls.
#[derive(Debug, Clone, Copy)]
pub struct WaterfallMistParticle {
    pub pos: [f32; 3],
    pub radius: f32,
    pub alpha: f32,
    pub site_id: u16,
}

/// Procedural 57-site waterfall cascade generator, animated `WorldVertex` ribbon builder,
/// and plunge-pool mist/spray emitter.
#[derive(Debug, Clone)]
pub struct WaterfallCascadeSystem {
    pub sites: Vec<WaterfallSite>,
}

impl WaterfallCascadeSystem {
    /// Generates all 57 procedural cliff & aqueduct waterfall sites across the 6 km × 6 km island.
    pub fn generate(terrain: &AegeanTerrain, seed: u64) -> Self {
        let mut sites = Vec::with_capacity(WATERFALL_SITE_COUNT);
        let s32 = (seed as u32) ^ ((seed >> 32) as u32).wrapping_mul(0x9e37_79b9);

        // 1. 12 Acropolis cliff cascades ringing the Acropolis limestone massif.
        let ac = AegeanTerrain::ACROPOLIS_CENTER;
        for i in 0..12_u16 {
            let angle = (i as f32 / 12.0) * std::f32::consts::TAU + 0.18 * hash2(i as i32, 1, s32);
            let r_top = 128.0 + 18.0 * hash2(i as i32, 2, s32);
            let r_bot = r_top + 28.0 + 14.0 * hash2(i as i32, 3, s32);
            let tx = (ac[0] + angle.cos() * r_top).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);
            let tz = (ac[2] + angle.sin() * r_top).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);
            let bx = (ac[0] + angle.cos() * r_bot).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);
            let bz = (ac[2] + angle.sin() * r_bot).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);

            let h_top = terrain.height_at(tx, tz).max(48.0);
            let h_bot = terrain.height_at(bx, bz).min(h_top - 14.0).max(2.0);
            sites.push(WaterfallSite {
                id: sites.len() as u16,
                category: WaterfallCategory::AcropolisCliff,
                top_pos: [tx, h_top, tz],
                bottom_pos: [bx, h_bot, bz],
                width_m: 2.2 + 2.4 * hash2(i as i32, 4, s32),
                flow_rate: 0.75 + 0.45 * hash2(i as i32, 5, s32),
                plunge_radius: 4.5 + 3.0 * hash2(i as i32, 6, s32),
                seed: s32.wrapping_add(i as u32 * 97),
            });
        }

        // 2. 18 Mount Parnassus mountain gorge waterfalls across the northern ridge.
        for i in 0..18_u16 {
            let fx = -2100.0 + (i as f32 / 17.0) * 4200.0 + 90.0 * (hash2(i as i32, 11, s32) - 0.5);
            let fz = -1150.0 - 950.0 * hash2(i as i32, 12, s32);
            let tx = fx.clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);
            let tz = fz.clamp(-WORLD_HALF_M + 40.0, -700.0);
            let bx = (tx + 24.0 * (hash2(i as i32, 13, s32) - 0.5))
                .clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);
            let bz = (tz + 26.0 + 22.0 * hash2(i as i32, 14, s32))
                .clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);

            let h_top = terrain.height_at(tx, tz).max(95.0);
            let h_bot = terrain.height_at(bx, bz).min(h_top - 22.0).max(12.0);
            sites.push(WaterfallSite {
                id: sites.len() as u16,
                category: WaterfallCategory::MountainGorge,
                top_pos: [tx, h_top, tz],
                bottom_pos: [bx, h_bot, bz],
                width_m: 3.4 + 4.2 * hash2(i as i32, 15, s32),
                flow_rate: 0.90 + 0.60 * hash2(i as i32, 16, s32),
                plunge_radius: 6.0 + 4.5 * hash2(i as i32, 17, s32),
                seed: s32.wrapping_add(1000 + i as u32 * 131),
            });
        }

        // 3. 15 Aqueduct spillways feeding Old Town & hillside terraces.
        for i in 0..15_u16 {
            let t = i as f32 / 14.0;
            let tx = lerp(-580.0, 420.0, t) + 28.0 * (hash2(i as i32, 21, s32) - 0.5);
            let tz = lerp(-680.0, 120.0, hash2(i as i32, 22, s32));
            let bx = tx + 10.0 * (hash2(i as i32, 23, s32) - 0.5);
            let bz = tz + 14.0 + 8.0 * hash2(i as i32, 24, s32);

            let base_y = terrain.height_at(bx, bz).max(4.0);
            let drop = 9.0 + 11.0 * hash2(i as i32, 25, s32);
            let h_top = terrain.height_at(tx, tz).max(base_y + drop);
            let h_bot = base_y.min(h_top - 7.5);
            sites.push(WaterfallSite {
                id: sites.len() as u16,
                category: WaterfallCategory::AqueductSpillway,
                top_pos: [tx, h_top, tz],
                bottom_pos: [bx, h_bot, bz],
                width_m: 1.6 + 1.5 * hash2(i as i32, 26, s32),
                flow_rate: 0.65 + 0.45 * hash2(i as i32, 27, s32),
                plunge_radius: 3.2 + 2.0 * hash2(i as i32, 28, s32),
                seed: s32.wrapping_add(2000 + i as u32 * 163),
            });
        }

        // 4. 12 Coastal sea-cave & headland cascades plunging to sea level (`y = 0.0`).
        for i in 0..12_u16 {
            let side = if i < 6 { -1.0 } else { 1.0 };
            let idx_in_side = (i % 6) as f32;
            let tx = side * (720.0 + idx_in_side * 340.0 + 40.0 * hash2(i as i32, 31, s32));
            let tz = 260.0 + 220.0 * hash2(i as i32, 32, s32);
            let tx = tx.clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);
            let bx = (tx + side * 8.0).clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);
            let bz = (tz + 18.0 + 12.0 * hash2(i as i32, 33, s32))
                .clamp(-WORLD_HALF_M + 40.0, WORLD_HALF_M - 40.0);

            let h_top = terrain.height_at(tx, tz).max(16.0);
            let h_bot = terrain.height_at(bx, bz).clamp(0.0, h_top - 10.0);
            sites.push(WaterfallSite {
                id: sites.len() as u16,
                category: WaterfallCategory::CoastalSeaCave,
                top_pos: [tx, h_top, tz],
                bottom_pos: [bx, h_bot, bz],
                width_m: 2.6 + 2.8 * hash2(i as i32, 34, s32),
                flow_rate: 0.80 + 0.50 * hash2(i as i32, 35, s32),
                plunge_radius: 5.0 + 3.5 * hash2(i as i32, 36, s32),
                seed: s32.wrapping_add(3000 + i as u32 * 199),
            });
        }

        debug_assert_eq!(sites.len(), WATERFALL_SITE_COUNT);
        Self { sites }
    }

    /// Returns the total number of waterfall sites (always 57).
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Returns `true` if there are no waterfall sites.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Builds animated `WorldVertex` cascade ribbon geometry for all sites within `max_dist_m` of `camera_pos`.
    pub fn build_cascade_mesh(
        &self,
        time_sec: f32,
        rain_intensity: f32,
        camera_pos: [f32; 3],
        max_dist_m: f32,
    ) -> (Vec<WorldVertex>, Vec<u32>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let max_d2 = max_dist_m * max_dist_m;

        for site in &self.sites {
            let mx = 0.5 * (site.top_pos[0] + site.bottom_pos[0]);
            let mz = 0.5 * (site.top_pos[2] + site.bottom_pos[2]);
            let dx = mx - camera_pos[0];
            let dz = mz - camera_pos[2];
            if dx * dx + dz * dz <= max_d2 {
                self.build_site_mesh(site, time_sec, rain_intensity, &mut vertices, &mut indices);
            }
        }

        (vertices, indices)
    }

    /// Appends animated `WorldVertex` cascade ribbon geometry for a single `site`.
    pub fn build_site_mesh(
        &self,
        site: &WaterfallSite,
        time_sec: f32,
        rain_intensity: f32,
        vertices: &mut Vec<WorldVertex>,
        indices: &mut Vec<u32>,
    ) {
        let segs_v = 8_usize;
        let segs_u = 3_usize;
        let base_idx = vertices.len() as u32;

        let dx = site.bottom_pos[0] - site.top_pos[0];
        let dz = site.bottom_pos[2] - site.top_pos[2];
        let horiz_len = (dx * dx + dz * dz).sqrt().max(0.5);
        let fwd_x = dx / horiz_len;
        let fwd_z = dz / horiz_len;
        let right_x = -fwd_z;
        let right_z = fwd_x;

        let surge = 1.0 + 0.35 * rain_intensity.clamp(0.0, 1.0);
        let scroll = time_sec * (2.6 * site.flow_rate * surge);

        for iv in 0..=segs_v {
            let v = iv as f32 / segs_v as f32;
            // Parabolic free-fall arc from cliff lip to plunge pool.
            let arc_v = v * v;
            let cx = lerp(site.top_pos[0], site.bottom_pos[0], v);
            let cz = lerp(site.top_pos[2], site.bottom_pos[2], v);
            let cy = lerp(site.top_pos[1], site.bottom_pos[1], arc_v);

            // Tangent & outward normal for lighting.
            let dy_dv = -2.0 * v * site.drop_height_m();
            let tangent = [dx, dy_dv, dz];
            let normal = normalize3([
                tangent[2] * right_z - tangent[1] * right_x,
                horiz_len * 0.35,
                tangent[0] * right_x - tangent[1] * right_z,
            ]);

            // Ribbon fans slightly wider near the plunge pool.
            let half_w = 0.5 * site.width_m * (0.85 + 0.35 * v);

            for iu in 0..=segs_u {
                let u = (iu as f32 / segs_u as f32) * 2.0 - 1.0;
                let ripple = (v * 14.0 - scroll + u * 2.5 + site.seed as f32 * 0.1).sin() * 0.18;
                let px = cx + right_x * (u * half_w) + normal[0] * ripple;
                let py = cy + ripple * 0.15;
                let pz = cz + right_z * (u * half_w) + normal[2] * ripple;

                // White aerated foam at lip & plunge base, turquoise-cerulean Aegean water mid-fall.
                let foam = ((1.0 - smoothstep(0.0, 0.22, v)) * 0.55
                    + smoothstep(0.68, 1.0, v) * 0.78
                    + 0.18 * (v * 18.0 - scroll * 1.4).sin().abs())
                .clamp(0.0, 1.0);
                let rgb = [
                    lerp(0.28, 0.92, foam),
                    lerp(0.68, 0.96, foam),
                    lerp(0.84, 0.98, foam),
                ];

                vertices.push(WorldVertex::new(
                    [px, py, pz],
                    normal,
                    rgb,
                    MAT_WATER_FOUNTAIN,
                    0.95,
                    (site.seed as f32 * 0.013 + v * 3.1).fract(),
                ));
            }
        }

        let stride = (segs_u + 1) as u32;
        for iv in 0..segs_v as u32 {
            for iu in 0..segs_u as u32 {
                let a = base_idx + iv * stride + iu;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }

    /// Emits animated plunge-pool mist and spray particles around visible waterfalls.
    pub fn emit_mist_bursts(
        &self,
        time_sec: f32,
        rain_intensity: f32,
        camera_pos: [f32; 3],
        max_dist_m: f32,
    ) -> Vec<WaterfallMistParticle> {
        let mut particles = Vec::new();
        let max_d2 = max_dist_m * max_dist_m;
        let surge = 1.0 + 0.45 * rain_intensity.clamp(0.0, 1.0);

        for site in &self.sites {
            let dx = site.bottom_pos[0] - camera_pos[0];
            let dz = site.bottom_pos[2] - camera_pos[2];
            if dx * dx + dz * dz > max_d2 {
                continue;
            }

            let burst_count = 6_usize;
            for b in 0..burst_count {
                let phase = (time_sec * 0.75 * site.flow_rate
                    + hash2(site.id as i32, b as i32, site.seed))
                .rem_euclid(1.0);
                let cycle = (time_sec * 0.75 * site.flow_rate
                    + hash2(site.id as i32, b as i32, site.seed))
                .floor() as i32;
                let angle =
                    hash3(site.id as i32, b as i32, cycle, 0xF0A1_0001) * std::f32::consts::TAU;
                let radial = phase * site.plunge_radius * surge;

                let px = site.bottom_pos[0] + angle.cos() * radial;
                let py = site.bottom_pos[1] + 0.4 + phase * (2.6 + 0.08 * site.drop_height_m());
                let pz = site.bottom_pos[2] + angle.sin() * radial;

                particles.push(WaterfallMistParticle {
                    pos: [px, py, pz],
                    radius: (0.45 + 1.35 * phase) * (site.width_m * 0.35).max(0.6),
                    alpha: (1.0 - phase) * (0.42 * site.flow_rate).clamp(0.15, 0.75),
                    site_id: site.id,
                });
            }
        }

        particles
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_preset_cycling_and_uniforms_pod() {
        assert_eq!(std::mem::size_of::<WeatherUniforms>(), 48);
        assert_eq!(std::mem::align_of::<WeatherUniforms>(), 4);

        let mut wc = WeatherController::new(WeatherPreset::AegeanSun);
        assert_eq!(wc.preset, WeatherPreset::AegeanSun);
        assert_eq!(wc.rain_intensity, 0.0);

        assert_eq!(wc.cycle_next(), WeatherPreset::GoldenHaze);
        assert_eq!(wc.cycle_next(), WeatherPreset::AegeanStorm);

        // Smoothly interpolate toward AegeanStorm.
        for _ in 0..80 {
            wc.update(0.1);
        }
        assert!(
            wc.rain_intensity > 0.85,
            "rain should ramp up in storm: {}",
            wc.rain_intensity
        );
        assert!(
            wc.wetness > 0.80,
            "wetness should ramp up in storm: {}",
            wc.wetness
        );
        assert!(
            wc.puddle_level > 0.70,
            "puddle_level should ramp up in storm: {}",
            wc.puddle_level
        );
        assert!(wc.cloud_coverage > 0.80);

        let u = wc.uniforms();
        let bytes = bytemuck::bytes_of(&u);
        assert_eq!(bytes.len(), 48);

        assert_eq!(wc.cycle_next(), WeatherPreset::PostRainSunset);
        assert_eq!(wc.cycle_next(), WeatherPreset::AegeanSun);
    }

    #[test]
    fn weather_auto_cycle_progresses() {
        let mut wc = WeatherController::new(WeatherPreset::AegeanSun);
        wc.set_auto_cycle(true, 5.0);
        for _ in 0..60 {
            wc.update(0.1);
        }
        assert_eq!(wc.preset, WeatherPreset::GoldenHaze);
    }

    #[test]
    fn drainage_runoff_and_grate_clogging_increase_water_film() {
        let terrain = AegeanTerrain::default();
        let mut drainage = StormDrainageField::from_terrain(&terrain, 40.0);
        assert!(!drainage.grates.is_empty());

        let (road_pt, _) = terrain.coastal_highway_point(0.25);
        let mut storm = WeatherController::new(WeatherPreset::AegeanStorm);
        for _ in 0..100 {
            storm.update(0.1);
        }

        // Clear grates vs heavily clogged grates at the same roadside gutter location.
        drainage.set_global_clog(0.0);
        let film_clear = drainage.water_film_mm_at_road_dist(
            -0.4,
            road_pt[0],
            road_pt[2],
            storm.rain_intensity,
            storm.puddle_level,
        );

        drainage.set_global_clog(0.95);
        let film_clogged = drainage.water_film_mm_at_road_dist(
            -0.4,
            road_pt[0],
            road_pt[2],
            storm.rain_intensity,
            storm.puddle_level,
        );

        assert!(
            film_clogged > film_clear + 1.0,
            "clogging grates must increase water film depth (clear={film_clear}, clogged={film_clogged})"
        );

        let mask_clear = StormDrainageField::film_mm_to_puddle_mask(film_clear, storm.wetness);
        let mask_clogged = StormDrainageField::film_mm_to_puddle_mask(film_clogged, storm.wetness);
        assert!(mask_clogged >= mask_clear);

        // 4-wheel hydroplaning factors stay in [0, 1] and increase with speed.
        let wheels = [
            [road_pt[0] - 0.9, road_pt[2] - 1.4],
            [road_pt[0] + 0.9, road_pt[2] - 1.4],
            [road_pt[0] - 0.9, road_pt[2] + 1.4],
            [road_pt[0] + 0.9, road_pt[2] + 1.4],
        ];
        let slow = drainage.wheel_hydroplane_factors(wheels, 4.0, &terrain, &storm);
        let fast = drainage.wheel_hydroplane_factors(wheels, 32.0, &terrain, &storm);
        for i in 0..4 {
            assert!((0.0..=1.0).contains(&fast[i]));
            assert!(fast[i] >= slow[i]);
        }
    }

    #[test]
    fn rain_particle_emitter_bounds_and_determinism() {
        let emitter = RainParticleEmitter::default();
        let cam = [120.0, 25.0, -80.0];

        let dry = WeatherController::new(WeatherPreset::AegeanSun);
        let empty = emitter.emit_with_height(cam, &dry, 1.5, |_, _| (10.0, false));
        assert!(empty.streaks.is_empty());
        assert!(empty.splashes.is_empty());

        let storm = WeatherController::new(WeatherPreset::AegeanStorm);
        let batch_a = emitter.emit_with_height(cam, &storm, 4.25, |_, _| (10.0, false));
        let batch_b = emitter.emit_with_height(cam, &storm, 4.25, |_, _| (10.0, false));

        assert_eq!(batch_a.streaks.len(), emitter.max_streaks);
        assert_eq!(batch_a.splashes.len(), emitter.max_splashes);
        assert_eq!(batch_a.streaks[0].start, batch_b.streaks[0].start);

        for s in &batch_a.streaks {
            let dx = s.start[0] - cam[0];
            let dz = s.start[2] - cam[2];
            assert!((dx * dx + dz * dz).sqrt() <= emitter.radius_m + 1e-3);
            assert!(s.start[1] >= s.end[1]);
            assert!(s.end[1] >= 10.0 - 1e-3);
        }

        for sp in &batch_a.splashes {
            let dx = sp.pos[0] - cam[0];
            let dz = sp.pos[2] - cam[2];
            assert!((dx * dx + dz * dz).sqrt() <= emitter.radius_m + 1e-3);
            assert!((0.0..=1.0).contains(&sp.alpha));
        }
    }

    #[test]
    fn waterfall_cascade_57_sites_and_mesh_generation() {
        let terrain = AegeanTerrain::default();
        let system = WaterfallCascadeSystem::generate(&terrain, 0xA74E_A100_2026);

        assert_eq!(system.len(), 57);
        assert!(!system.is_empty());

        let mut acropolis = 0;
        let mut gorge = 0;
        let mut aqueduct = 0;
        let mut cave = 0;

        for site in &system.sites {
            assert!(site.top_pos[0].abs() <= WORLD_HALF_M);
            assert!(site.top_pos[2].abs() <= WORLD_HALF_M);
            assert!(site.bottom_pos[0].abs() <= WORLD_HALF_M);
            assert!(site.bottom_pos[2].abs() <= WORLD_HALF_M);
            assert!(
                site.drop_height_m() > 5.0,
                "site {} drop height too small: {}",
                site.id,
                site.drop_height_m()
            );
            match site.category {
                WaterfallCategory::AcropolisCliff => acropolis += 1,
                WaterfallCategory::MountainGorge => gorge += 1,
                WaterfallCategory::AqueductSpillway => aqueduct += 1,
                WaterfallCategory::CoastalSeaCave => cave += 1,
            }
        }
        assert_eq!(acropolis, 12);
        assert_eq!(gorge, 18);
        assert_eq!(aqueduct, 15);
        assert_eq!(cave, 12);

        // Build animated cascade mesh & mist bursts across the entire island.
        let (verts, indices) = system.build_cascade_mesh(2.5, 0.8, [0.0, 20.0, 0.0], 6000.0);
        assert!(!verts.is_empty());
        assert!(!indices.is_empty());
        assert_eq!(indices.len() % 3, 0);
        for &idx in &indices {
            assert!((idx as usize) < verts.len());
        }

        let mist = system.emit_mist_bursts(2.5, 0.8, [0.0, 20.0, 0.0], 6000.0);
        assert_eq!(mist.len(), 57 * 6);
    }
}
