//! Time of day and weather for the playable island.
//!
//! One authoritative [`SharedWorldWeather`] (foreplay-core `world_groundwork`)
//! steps toward the chosen [`WeatherKind`] preset while a clock moves the sun
//! and moon ([`solar_angles`]). Every frame [`WeatherSystem::env`] turns that
//! state into the renderer's [`Env`]: key light (sun by day, moon by night),
//! sky / ambient / cloud light, fog, wetness and puddles, rain, wind and
//! lightning flashes. Ideas follow foreplay-player `fernbank_world_fx` /
//! `hyper_climate` (wet-surface coupling, lightning cadence, wind gusts); the
//! numbers are our own.
//!
//! Command line (read once at start, see [`WeatherSystem::from_args`]):
//! `--time HH:MM` start time (default 09:00), `--time-scale X` game seconds
//! per real second (default 24: a day passes in an hour, 0 freezes the
//! clock), `--weather clear|cloudy|rain|storm` (default clear),
//! `--weather-cycle` drift between weathers on its own.

use crate::render::Env;
use bevy_math::{Vec2, Vec3};
use foreplay_core::world_groundwork::{solar_angles, SharedWorldWeather, WeatherPreset};

/// Local horizontal air velocity in m/s (world X and Z). The input is the
/// current shared weather vector, including its slow gust. Two travelling
/// waves add local variation without a second weather clock or field.
/// Shelter is the fraction blocked, from open air (0) to fully enclosed (1).
/// Keep these phases in sync with local_wind in shaders/scene.wgsl.
#[must_use]
pub fn wind_at(base: Vec2, position: Vec3, t: f32, shelter: f32) -> Vec2 {
    if !base.is_finite() || !position.is_finite() || !t.is_finite() || !shelter.is_finite() {
        return Vec2::ZERO;
    }
    let direction = base.normalize_or_zero();
    let p = Vec2::new(position.x, position.z);
    let along = p.dot(direction);
    let across = p.dot(direction.perp());
    let swell = (0.12 * along + 0.05 * across - 0.91 * t).sin();
    let eddy = (0.27 * along - 0.19 * across - 1.73 * t).sin();
    let air = base * (1.0 + 0.16 * swell + 0.06 * eddy) + base.perp() * (0.09 * eddy);
    air * (1.0 - shelter.clamp(0.0, 1.0))
}

/// Use the existing forest mask near the ground, tapering shelter above
/// the canopy. Height and attenuation are visual tuning parameters.
pub(super) fn canopy(lay: &crate::layout::Layout, at: Vec3) -> f32 {
    let height = at.y - lay.h(at.x, at.z);
    0.55 * lay.masks(at.x, at.z).forest * ((12.0 - height) / 10.0).clamp(0.0, 1.0)
}

/// Site latitude and solar declination of the island's sky (a late-spring
/// Aegean island). With [`AZIMUTH_OFFSET`] the 09:00 sun lands where the
/// fixed morning sun of the static views is (azimuth 48 deg, 38 deg up).
pub const LATITUDE: f32 = 38.0;
pub const DECLINATION: f32 = 5.0;
/// Island compass relative to the solar azimuth (deg).
pub const AZIMUTH_OFFSET: f32 = -69.4;

/// The four island weathers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherKind {
    Clear,
    Cloudy,
    Rain,
    Storm,
}

impl WeatherKind {
    pub const ALL: [WeatherKind; 4] = [WeatherKind::Clear, WeatherKind::Cloudy, WeatherKind::Rain, WeatherKind::Storm];

    pub fn preset(self) -> WeatherPreset {
        match self {
            Self::Clear => WeatherPreset::ClearCoastal,
            Self::Cloudy => WeatherPreset::Overcast,
            Self::Rain => WeatherPreset::CoastalRain,
            Self::Storm => WeatherPreset::MonsoonStorm,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "clear" | "sun" | "sunny" => Self::Clear,
            "cloudy" | "overcast" | "clouds" => Self::Cloudy,
            "rain" | "rainy" => Self::Rain,
            "storm" | "thunder" | "thunderstorm" => Self::Storm,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Cloudy => "cloudy",
            Self::Rain => "rain",
            Self::Storm => "storm",
        }
    }
}

/// Parse `HH:MM` (or `HH`) into hours.
pub fn parse_time(s: &str) -> Option<f32> {
    let mut it = s.split(':');
    let h: f32 = it.next()?.trim().parse().ok()?;
    let m: f32 = it.next().map_or(Some(0.0), |m| m.trim().parse().ok())?;
    ((0.0..24.0).contains(&h) && (0.0..60.0).contains(&m)).then_some(h + m / 60.0)
}

/// A lightning strike: where, how far from the camera when it struck, and
/// how long ago (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strike {
    pub pos: Vec3,
    pub dist: f32,
    pub age: f32,
    pub seed: u32,
}

/// Clock + weather state machine.
#[derive(Clone, Debug)]
pub struct WeatherSystem {
    /// Local solar time (hours, 0..24).
    pub hour: f32,
    /// Game seconds per real second.
    pub time_scale: f32,
    pub kind: WeatherKind,
    /// Drift between weathers on its own.
    pub cycle: bool,
    pub state: SharedWorldWeather,
    next_change: f32,
    next_strike: f32,
    rng: u64,
    /// Recent strikes (bolts drawn for 0.35 s, thunder rolls later).
    pub strikes: Vec<Strike>,
    /// Strikes since the last [`Self::take_new_strikes`] (thunder audio).
    new_strikes: Vec<Strike>,
    elapsed: f32,
    cam: Vec3,
}

impl Default for WeatherSystem {
    fn default() -> Self {
        Self::new(9.0, 60.0, WeatherKind::Clear)
    }
}

impl WeatherSystem {
    pub fn new(hour: f32, time_scale: f32, kind: WeatherKind) -> Self {
        let mut state = SharedWorldWeather::from_preset(kind.preset());
        let (el, az) = solar_angles(hour, LATITUDE, DECLINATION);
        state.sun_elevation_deg = el;
        state.sun_azimuth_deg = az;
        Self { hour: hour.rem_euclid(24.0), time_scale, kind, cycle: false, state, next_change: 240.0, next_strike: 2.5, rng: 0x5eed_1234_abcd_0001, strikes: Vec::new(), new_strikes: Vec::new(), elapsed: 0.0, cam: Vec3::ZERO }
    }

    /// From the command line (`--time`, `--time-scale`, `--weather`,
    /// `--weather-cycle`) or the environment (`FP_TIME`, `FP_TIME_SCALE`,
    /// `FP_WEATHER`).
    pub fn from_args() -> Self {
        Self::from_arg_list(&std::env::args().collect::<Vec<_>>())
    }

    pub fn from_arg_list(args: &[String]) -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
        let hour = flag("--time").or_else(|| env("FP_TIME")).and_then(|s| parse_time(&s)).unwrap_or(9.0);
        let scale = flag("--time-scale").or_else(|| env("FP_TIME_SCALE")).and_then(|s| s.parse::<f32>().ok()).unwrap_or(24.0).max(0.0);
        let kind = flag("--weather").or_else(|| env("FP_WEATHER")).and_then(|s| WeatherKind::parse(&s)).unwrap_or(WeatherKind::Clear);
        let mut w = Self::new(hour, scale, kind);
        w.cycle = args.iter().any(|a| a == "--weather-cycle");
        w
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / 16_777_216.0
    }

    /// Change the weather (the state eases over ~5 s, puddles slower).
    pub fn set_weather(&mut self, kind: WeatherKind) {
        self.kind = kind;
    }

    /// Camera position (strikes land around it).
    pub fn set_camera(&mut self, eye: Vec3) {
        self.cam = eye;
    }

    /// Advance `dt` real seconds.
    pub fn step(&mut self, dt: f32) {
        if !(dt > 0.0) {
            return;
        }
        self.elapsed += dt;
        self.hour = (self.hour + dt * self.time_scale / 3600.0).rem_euclid(24.0);
        if self.cycle {
            self.next_change -= dt;
            if self.next_change <= 0.0 {
                let r = self.rand();
                self.kind = WeatherKind::ALL[((r * 4.0) as usize).min(3)];
                self.next_change = 180.0 + self.rand() * 240.0;
            }
        }
        self.state.step_with_clock(dt, self.kind.preset(), self.hour, LATITUDE, DECLINATION);
        // lightning: Poisson strikes while the storm is in full swing
        for s in &mut self.strikes {
            s.age += dt;
        }
        self.strikes.retain(|s| s.age < 8.0);
        let storminess = ((self.state.rain_intensity - 0.6) / 0.3).clamp(0.0, 1.0) * f32::from(u8::from(self.kind.preset().has_lightning()));
        if storminess > 0.0 {
            self.next_strike -= dt * storminess;
            if self.next_strike <= 0.0 {
                let a = self.rand() * std::f32::consts::TAU;
                let d = 250.0 + self.rand() * 1600.0;
                let pos = self.cam + Vec3::new(a.cos() * d, 0.0, a.sin() * d);
                let seed = (self.rand() * 1e6) as u32;
                let s = Strike { pos: Vec3::new(pos.x, 0.0, pos.z), dist: d, age: 0.0, seed };
                self.strikes.push(s);
                self.new_strikes.push(s);
                self.next_strike = 3.0 + self.rand() * 9.0;
            }
        }
    }

    /// Strikes since the last call (each once).
    pub fn take_new_strikes(&mut self) -> Vec<Strike> {
        std::mem::take(&mut self.new_strikes)
    }

    /// Lightning flash 0..1 now (double flicker, fades over ~0.4 s, dimmer far away).
    pub fn flash(&self) -> f32 {
        self.strikes
            .iter()
            .map(|s| {
                let t = s.age;
                let flick = (-t * 9.0).exp() + 0.7 * (-((t - 0.12) * 30.0).powi(2)).exp() + 0.4 * (-((t - 0.26) * 26.0).powi(2)).exp();
                flick * (1.0 - (s.dist / 2500.0)).clamp(0.25, 1.0)
            })
            .fold(0.0, f32::max)
            .min(1.2)
    }

    /// Sun direction (unit, toward the sun) on the island's compass.
    pub fn sun_dir(&self) -> Vec3 {
        compass(self.state.sun_elevation_deg, self.state.sun_azimuth_deg)
    }

    /// The moon, roughly opposite the sun (a waning-gibbous night moon).
    pub fn moon_dir(&self) -> Vec3 {
        let (el, az) = solar_angles((self.hour + 11.2).rem_euclid(24.0), LATITUDE, -DECLINATION - 4.0);
        compass(el, az)
    }

    /// Wind (m/s, xz) with slow gusts.
    pub fn wind(&self) -> Vec2 {
        let w = self.state.wind_vector;
        let base = Vec2::new(w[0], w[2]);
        let t = self.elapsed;
        let gust = 1.0 + 0.25 * (t * 0.37).sin() * (t * 0.11 + 1.3).sin() + 0.12 * (t * 1.7).sin();
        base * gust
    }

    /// Fraction of the night 0 (day) .. 1 (dark): from civil twilight on.
    pub fn night(&self) -> f32 {
        1.0 - smoothstep(-7.0, 3.0, self.state.sun_elevation_deg)
    }

    /// The renderer's lighting environment for this instant.
    pub fn env(&self) -> Env {
        let st = &self.state;
        let el = st.sun_elevation_deg;
        let sun = self.sun_dir();
        let moon = self.moon_dir();
        let cover = st.cloud_coverage;
        let rain = st.rain_intensity;
        // overcast dims and flattens the key light
        let overcast = smoothstep(0.35, 0.95, cover);
        let storm_dark = smoothstep(0.5, 0.95, rain);
        let day = smoothstep(-4.0, 6.0, el);
        let night = self.night();
        // sun: 5.2 at the 38 deg morning sun, warmer and dimmer toward the horizon
        let sun_k = ((el.to_radians().sin().max(0.0) / 38f32.to_radians().sin()).powf(0.55)).min(1.12) * smoothstep(-3.5, 4.0, el);
        let low = 1.0 - smoothstep(3.0, 26.0, el);
        let sun_col = Vec3::new(1.0, 0.93, 0.83).lerp(Vec3::new(1.0, 0.60, 0.30), low);
        let moon_up = smoothstep(-2.0, 10.0, moon.y.asin().to_degrees());
        let (key_dir, key_i, key_col) = if el > -3.5 || moon_up <= 0.0 {
            (sun, 5.2 * sun_k, sun_col)
        } else {
            (moon, 0.22 * moon_up * smoothstep(-3.5, -10.0, el), Vec3::new(0.55, 0.66, 1.0))
        };
        let key_i = key_i * (1.0 - 0.82 * overcast) * (1.0 - 0.6 * storm_dark);
        // sky / ambient: twilight ramp to a dark night, grey and dim under rain
        let twilight = smoothstep(-12.0, 8.0, el);
        let sky_scale = (0.004 + 0.996 * twilight * twilight) * (1.0 - 0.35 * overcast) * (1.0 - 0.45 * storm_dark);
        let grey = Vec3::splat(0.78) * Vec3::new(0.97, 1.0, 1.04);
        let sky_tint = Vec3::ONE.lerp(grey, overcast * 0.85);
        let ambient = (0.035 + 0.965 * twilight) * (1.0 - 0.25 * overcast) * (1.0 - 0.35 * storm_dark) + 0.03 * moon_up * night;
        let cloud_light = (0.01 + 0.99 * day) * (1.0 - 0.55 * storm_dark) * (1.0 - 0.2 * overcast);
        let exposure = (1.0 + 2.6 * night) * (1.0 + 0.35 * overcast * day);
        let wet = smoothstep(0.08, 0.45, st.puddle_wetness);
        let puddles = smoothstep(0.35, 0.95, st.puddle_wetness);
        Env {
            sun_dir: key_dir,
            sun_intensity: key_i,
            sun_color: key_col,
            exposure,
            sky_scale,
            sky_tint,
            ambient,
            cloud_light,
            night: night.max(storm_dark * 0.55),
            moon_dir: moon,
            cloud_cover: (0.42 + (cover - 0.18) * 0.7).clamp(0.3, 0.96),
            cloud_boost: -0.03 + overcast * 0.12,
            fog: 1.0 + st.fog_density * 6.0 + rain * 5.0,
            wet,
            puddles,
            rain,
            wind: self.wind(),
            flash: self.flash(),
            point_lights: [[0.0; 4]; 2],
            bend: 0.0,
            camera_roll: 0.0,
        }
    }

    /// HUD clock text, e.g. `21:40 rain`.
    pub fn label(&self) -> String {
        let m = (self.hour * 60.0).round() as u32 % (24 * 60);
        format!("{:02}:{:02} {}", m / 60, m % 60, self.kind.name())
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Unit vector toward elevation / solar azimuth on the island compass.
fn compass(el_deg: f32, az_deg: f32) -> Vec3 {
    let el = el_deg.to_radians();
    let az = (az_deg + AZIMUTH_OFFSET).to_radians();
    Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos()).normalize()
}

#[cfg(test)]
mod tests {
    #[test]
    fn spatial_wind_tracks_weather_and_shelter() {
        let base = Vec2::new(-4.0, 3.0);
        let p = Vec3::new(7.0, 2.0, -13.0);
        let w = wind_at(base, p, 1.0, 0.0);
        assert_eq!(wind_at(base, p, 1.0, 0.5), w * 0.5);
        assert_eq!(wind_at(base, p, 1.0, 1.0), Vec2::ZERO);
        assert_eq!(wind_at(Vec2::ZERO, p, 1.0, 0.0), Vec2::ZERO);
        assert_eq!(wind_at(base, p, f32::NAN, 0.0), Vec2::ZERO);
        assert_ne!(w, wind_at(base, p + Vec3::X * 12.0, 1.0, 0.0));
        for i in 0..240 {
            let a = wind_at(base, p, i as f32 / 120.0, 0.0);
            let b = wind_at(base, p, (i + 1) as f32 / 120.0, 0.0);
            assert!(a.dot(base) > 0.0 && a.length() < 1.25 * base.length());
            assert!(a.distance(b) < 0.02);
        }
    }

    use super::*;

    #[test]
    fn nine_am_clear_matches_the_tuned_morning() {
        let w = WeatherSystem::new(9.0, 0.0, WeatherKind::Clear);
        let e = w.env();
        let d = Env::default();
        assert!(e.sun_dir.angle_between(d.sun_dir).to_degrees() < 3.0, "09:00 sun {:?} vs {:?}", e.sun_dir, d.sun_dir);
        assert!((e.sun_intensity - 5.2).abs() < 0.4 && e.night == 0.0 && e.wet < 0.01);
        assert!((e.sky_scale - 1.0).abs() < 0.05 && (e.ambient - 1.0).abs() < 0.05);
    }

    #[test]
    fn night_has_a_dim_moon_stars_and_lamps() {
        let w = WeatherSystem::new(23.5, 0.0, WeatherKind::Clear);
        let e = w.env();
        assert!(e.night > 0.99 && e.sky_scale < 0.02 && e.ambient < 0.1, "{e:?}");
        assert!(e.sun_intensity < 0.3 && e.sun_dir.y > 0.0, "moon key light {e:?}");
        assert!(e.exposure > 2.5);
        let dusk = WeatherSystem::new(18.4, 0.0, WeatherKind::Clear).env();
        assert!(dusk.night > 0.1 && dusk.night < 0.95, "dusk {dusk:?}");
    }

    #[test]
    fn clock_runs_at_time_scale_and_parses() {
        let mut w = WeatherSystem::new(23.9, 60.0, WeatherKind::Clear);
        for _ in 0..120 {
            w.step(1.0);
        }
        assert!((w.hour - 1.9).abs() < 0.01, "wrapped to {}", w.hour);
        assert_eq!(parse_time("21:30"), Some(21.5));
        assert_eq!(parse_time("25:00"), None);
        let args: Vec<String> = ["x", "--time", "06:15", "--weather", "storm", "--time-scale", "0"].iter().map(|s| s.to_string()).collect();
        let w = WeatherSystem::from_arg_list(&args);
        assert_eq!(w.kind, WeatherKind::Storm);
        assert!((w.hour - 6.25).abs() < 1e-4 && w.time_scale == 0.0);
    }

    #[test]
    fn rain_wets_and_storm_strikes_lightning() {
        let mut w = WeatherSystem::new(14.0, 0.0, WeatherKind::Clear);
        w.set_weather(WeatherKind::Storm);
        let mut strikes = 0;
        let mut flash_max = 0.0f32;
        for _ in 0..(120 * 40) {
            w.step(1.0 / 120.0);
            strikes += w.take_new_strikes().len();
            flash_max = flash_max.max(w.flash());
        }
        let e = w.env();
        assert!(e.wet > 0.9 && e.puddles > 0.8 && e.rain > 0.8, "{e:?}");
        assert!(e.wind.length() > 12.0, "storm wind {:?}", e.wind);
        assert!(e.sun_intensity < 1.5 && e.sky_tint.x < 0.9);
        assert!(strikes >= 2 && flash_max > 0.5, "{strikes} strikes, flash {flash_max}");
        // drying out again
        w.set_weather(WeatherKind::Clear);
        for _ in 0..(120 * 30) {
            w.step(1.0 / 120.0);
        }
        assert!(w.env().puddles < 0.2 && w.env().rain < 0.05);
    }
}
