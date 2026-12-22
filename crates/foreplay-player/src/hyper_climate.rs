// SPDX-License-Identifier: MPL-2.0
//! Local sky inputs. Mirrors BP_Sun (BP_Sun.uasset), AC_GS_Time
//! (LI_Locomotion.umap), AC_Biome_WeatherManager (AC_Biome_WeatherManager.uasset)
//! and Update Light Rot (BP_EventListener_Light_Setting.uasset).
//!
//! Showcase, the optional clock and event-driven pitch are different modes.
//! The orbit approximation, exposure, cloud field and order of automatic
//! weather changes are Foreplay presentation choices. No wall-clock samples.
use bevy_math::{Vec2, Vec3};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Climate {
    schema: String,
    sun: Sun,
    clock: Clock,
    profiles: Vec<Profile>,
    initial: usize,
    relay: Relay,
}
#[derive(Deserialize)]
struct Sun {
    direction: [f32; 3],
    intensity: f32,
    color: [f32; 3],
}
#[derive(Deserialize)]
struct Clock {
    day: f64,
    night: f64,
    dawn: f64,
    dusk: f64,
    elapsed: f64,
    angle: f32,
    epoch: [u32; 3],
    update: f64,
    moon: f32,
    moon_rgb: [f32; 3],
    aurora: bool,
    dawn_fade: f64,
    dusk_fade: f64,
}
#[derive(Deserialize)]
struct Relay {
    period: f64,
    increment: f64,
}
#[derive(Deserialize)]
struct Profile {
    name: String,
    fade: f64,
    duration: f64,
    fog: f32,
    clouds: f32,
    brightness: f32,
    color: [f32; 3],
    direction: [f32; 3],
    wind: f32,
    wet: f32,
    puddles: f32,
    rain: f32,
    snow: f32,
    dust: f32,
    offset: [f32; 2],
}
#[derive(Clone, Copy, Debug)]
struct Air {
    fog: f32,
    clouds: f32,
    brightness: f32,
    color: Vec3,
    wind: Vec2,
    wet: f32,
    puddles: f32,
    rain: f32,
    snow: f32,
    dust: f32,
    hail: f32,
    thunder: f32,
}
impl Air {
    fn mix(self, b: Self, x: f32) -> Self {
        let x = x.clamp(0., 1.);
        let t = x * x * (3. - 2. * x);
        let m = |a: f32, b: f32| a + (b - a) * t;
        Self {
            fog: m(self.fog, b.fog),
            clouds: m(self.clouds, b.clouds),
            brightness: m(self.brightness, b.brightness),
            color: self.color.lerp(b.color, t),
            wind: self.wind.lerp(b.wind, t),
            wet: m(self.wet, b.wet),
            puddles: m(self.puddles, b.puddles),
            rain: m(self.rain, b.rain),
            snow: m(self.snow, b.snow),
            dust: m(self.dust, b.dust),
            hail: m(self.hail, b.hail),
            thunder: m(self.thunder, b.thunder),
        }
    }
}
fn rgb(v: [f32; 3]) -> bool {
    v.iter().all(|x| (0.0..=1.0).contains(x))
}
impl Profile {
    fn valid(&self) -> bool {
        !self.name.is_empty()
            && self.name.len() <= 32
            && self.name.bytes().all(|b| b.is_ascii_alphabetic())
            && (0.01..=60.).contains(&self.fade)
            && (self.fade..=3600.).contains(&self.duration)
            && (0.0..=3.).contains(&self.fog)
            && (-1.0..=1.0).contains(&self.clouds)
            && rgb(self.color)
            && self.direction.iter().all(|v| v.abs() <= 1.)
            && self.offset.iter().all(|v| v.abs() <= 100.)
            && [
                self.brightness,
                self.wet,
                self.puddles,
                self.rain,
                self.wind,
                self.dust,
            ]
            .iter()
            .all(|x| (0.0..=1.0).contains(x))
            && (0.0..=2.).contains(&self.snow)
    }
    fn air(&self) -> Air {
        let wind = Vec2::new(self.direction[1], -self.direction[0]).normalize_or_zero() * self.wind;
        Air {
            fog: self.fog,
            clouds: self.clouds,
            brightness: self.brightness,
            color: Vec3::from(self.color),
            wind,
            wet: self.wet,
            puddles: self.puddles,
            rain: self.rain,
            // The sand profile uses both accumulation channels for dust.
            snow: if self.dust > 0. { 0. } else { self.snow },
            dust: self.dust,
            hail: f32::from(self.name == "HailStorm"),
            thunder: f32::from(self.name.starts_with("Thunderstorm")),
        }
    }
}
impl Clock {
    fn valid(&self) -> bool {
        (1.0..=86400.).contains(&self.day)
            && (1.0..=86400.).contains(&self.night)
            && (0.0..self.day + self.night).contains(&self.elapsed)
            && (0.0..24.).contains(&self.dawn)
            && (self.dawn + 1.0..=23.9).contains(&self.dusk)
            && (0.001..=1.).contains(&self.update)
            && (1.0..=89.).contains(&self.angle)
            && (0.0..=5.0).contains(&self.moon)
            && rgb(self.moon_rgb)
            && (0.01..=2.).contains(&self.dawn_fade)
            && (0.01..=2.).contains(&self.dusk_fade)
            && (1..=12).contains(&self.epoch[1])
            && (1..=31).contains(&self.epoch[2])
    }
    fn hour(&self, t: f64) -> f64 {
        // The stored duration is elapsed since dusk, with asymmetric day
        // and night speeds. Round the serialized f32 period to milliseconds.
        let step = (self.update * 1000.).round() * 0.001;
        let e = (self.elapsed + (t / step).floor() * step).rem_euclid(self.day + self.night);
        let span = self.dusk - self.dawn;
        if e < self.night {
            (self.dusk + e / self.night * (24. - span)) % 24.
        } else {
            self.dawn + (e - self.night) / self.day * span
        }
    }
    fn orbit(&self, h: f64) -> (Vec3, f32) {
        let span = self.dusk - self.dawn;
        let day = (self.dawn..self.dusk).contains(&h);
        let phase = if day {
            (h - self.dawn) / span
        } else {
            1. + (h - self.dusk).rem_euclid(24.) / (24. - span)
        };
        let (s, c) = (phase as f32 * std::f32::consts::PI).sin_cos();
        let (v, b) = self.angle.to_radians().sin_cos();
        let fade = ((h - self.dawn) / self.dawn_fade + 0.5)
            .min((self.dusk - h) / self.dusk_fade + 0.5)
            .clamp(0., 1.) as f32;
        (Vec3::new(c, s * v, s * b), fade * fade * (3. - 2. * fade))
    }
}
impl Climate {
    fn parse(data: &[u8]) -> Result<Self, String> {
        if data.len() > 64 * 1024 {
            return Err("Oversized climate profile".into());
        }
        let v: Self = serde_json::from_slice(data).map_err(|e| format!("Climate data: {e}"))?;
        if v.schema != "foreplay.hyper_climate/1"
            || !v.clock.valid()
            || v.profiles.len() != 14
            || v.initial >= v.profiles.len()
            || v.profiles.iter().enumerate().any(|(i, p)| {
                !p.valid()
                    || v.profiles[..i]
                        .iter()
                        .any(|a| p.name.eq_ignore_ascii_case(&a.name))
            })
            || (Vec3::from(v.sun.direction).length_squared() - 1.).abs() > 0.001
            || !rgb(v.sun.color)
            || !(0.1..=64.).contains(&v.sun.intensity)
            || !(0.001..=0.1).contains(&v.relay.period)
            || !(0.00025..=1.).contains(&v.relay.increment)
        {
            return Err("Invalid local weather or lighting inputs".into());
        }
        Ok(v)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum Time {
    Showcase,
    Clock,
    Hour(f64),
}
impl Time {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "showcase" => Ok(Self::Showcase),
            "cycle" => Ok(Self::Clock),
            s => s
                .parse::<f64>()
                .ok()
                .filter(|v| (0.0..24.).contains(v))
                .map(Self::Hour)
                .ok_or_else(|| "Use --time showcase, cycle, or a decimal hour in [0,24)".into()),
        }
    }
}
#[derive(Copy, Clone)]
struct Pitch {
    from: f32,
    to: f32,
    t: f64,
}
impl Pitch {
    fn at(self, relay: &Relay, now: f64) -> f32 {
        let ticks = ((now - self.t) / relay.period + 1e-9).floor().max(0.) as usize;
        if ticks == 0 {
            return self.from;
        }
        // Graph feeds GetActorRotation back into FInterpEaseInOut, exponent 1.
        // Alpha is increased *before* the >= 1 timer-stop branch.
        let mut v = self.from as f64;
        for i in 1..=ticks.min((1. / relay.increment).ceil() as usize) {
            let a = i as f64 * relay.increment;
            if a >= 1. {
                break;
            }
            let current = if v < -90. {
                -180. - v
            } else if v > 90. {
                180. - v
            } else {
                v
            };
            v = current + (self.to as f64 - current) * a;
        }
        v as f32
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Sky {
    pub light: Vec3,
    pub day: f32,
    key: Vec3,
    fog: f32,
    ambient: Vec3,
    cloud: f32,
    wind: Vec2,
    pub wet: f32,
    puddles: f32,
    rain: f32,
    snow: f32,
    dust: f32,
    hail: f32,
    haze: Vec3,
    aurora: f32,
}
pub(crate) const WORDS: usize = 24;
impl Sky {
    pub(crate) fn write(self, v: &mut [f32]) {
        let [x, y] = self.wind.to_array();
        for (dst, src) in v.chunks_exact_mut(4).zip([
            self.light.extend(self.day).to_array(),
            self.key.extend(self.fog).to_array(),
            self.ambient.extend(self.cloud).to_array(),
            [x, y, self.wet, self.puddles],
            [self.rain, self.snow, self.dust, self.hail],
            self.haze.extend(self.aurora).to_array(),
        ]) {
            dst.copy_from_slice(&src);
        }
    }
}

pub(crate) struct Atmosphere {
    source: Climate,
    time: Time,
    selected: Option<usize>,
    blend: Option<(Air, f64)>,
    pitch: Option<Pitch>,
    last_request: Option<f32>,
    previous: f64,
}
impl Atmosphere {
    pub(crate) fn open(archive: &Path) -> Result<Self, String> {
        let path = archive.join("scene/climate.json");
        let b = crate::hyper_widgets::read(&path, 64 * 1024)
            .map_err(|e| format!("Run scripts/ue_hyper_climate.py --write. {e}"))?;
        let source = Climate::parse(&b)?;
        Ok(Self::new(source))
    }
    fn new(source: Climate) -> Self {
        Self {
            selected: Some(source.initial),
            source,
            time: Time::Showcase,
            blend: None,
            pitch: None,
            last_request: None,
            previous: 0.,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.pitch = None;
        self.last_request = None;
        self.blend = None;
        self.previous = 0.;
    }
    pub(crate) fn configure(&mut self, time: &str, condition: Option<&str>) -> Result<(), String> {
        let time = Time::parse(time)?;
        let profiles = &self.source.profiles;
        self.selected = match condition {
            None => Some(self.source.initial),
            Some("cycle") => None,
            Some(s) => Some(
                profiles
                    .iter()
                    .position(|p| p.name.eq_ignore_ascii_case(s))
                    .ok_or_else(|| {
                        format!(
                            "Choose --weather cycle or one of {}",
                            profiles
                                .iter()
                                .map(|p| p.name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })?,
            ),
        };
        self.time = time;
        self.reset();
        Ok(())
    }
    pub(crate) fn names(&self) -> Vec<String> {
        self.source
            .profiles
            .iter()
            .map(|p| p.name.clone())
            .collect()
    }
    pub(crate) fn next_time(&mut self) -> String {
        self.pitch = None;
        let (next, label) = match self.time {
            Time::Showcase => (Time::Hour(17.65), "Sunset     17:39"),
            Time::Hour(17.65) => (Time::Hour(22.), "Moonlight     22:00"),
            Time::Hour(22.) => (Time::Hour(6.2), "Sunrise     06:12"),
            Time::Hour(6.2) => (Time::Hour(12.), "Noon     12:00"),
            Time::Clock => (Time::Showcase, "Showcase daylight"),
            _ => (Time::Clock, "Day and night     19 min"),
        };
        self.time = next;
        format!("{label}     /    F3   Change light")
    }
    pub(crate) fn next_weather(&mut self, t: f64) -> String {
        let old = self.weather(t);
        let profiles = &self.source.profiles;
        let n = self
            .selected
            .map(|i| (i + 1) % profiles.len())
            .unwrap_or(self.source.initial);
        self.selected = if self.selected.is_some() && n == self.source.initial {
            None
        } else {
            Some(n)
        };
        self.blend = Some((old, t));
        let label = self
            .selected
            .map(|i| profiles[i].name.as_str())
            .unwrap_or("Automatic");
        format!("{label}     /    F4   Change weather")
    }
    fn weather(&self, t: f64) -> Air {
        let profiles = &self.source.profiles;
        let (air, fade) = match self.selected {
            Some(i) => (profiles[i].air(), profiles[i].fade),
            None => {
                // A repeatable gallery sweep starting on the default DA.
                let period = profiles.iter().map(|p| p.duration).sum::<f64>();
                let mut offset = t.rem_euclid(period);
                let mut i = self.source.initial;
                for _ in 0..profiles.len() {
                    if offset < profiles[i].duration {
                        break;
                    }
                    offset -= profiles[i].duration;
                    i = (i + 1) % profiles.len();
                }
                let prev = &profiles[(i + profiles.len() - 1) % profiles.len()];
                let p = &profiles[i];
                let current = if t < p.fade {
                    p.air()
                } else {
                    prev.air().mix(p.air(), (offset / p.fade) as f32)
                };
                (current, p.fade)
            }
        };
        if let Some((v, start)) = self.blend {
            v.mix(air, ((t - start) / fade) as f32)
        } else {
            air
        }
    }
    pub(crate) fn acoustics(&self, t: f64) -> [f32; 4] {
        let a = self.weather(t);
        [a.rain, a.wind.length(), a.thunder, self.orbit(t).1]
    }
    fn orbit(&self, t: f64) -> (Vec3, f32) {
        let clock = &self.source.clock;
        match self.time {
            Time::Showcase => (Vec3::from(self.source.sun.direction), 1.),
            Time::Clock => clock.orbit(clock.hour(t)),
            Time::Hour(h) => clock.orbit(h),
        }
    }
    /// Sample relay edges at game speed even when rendering skips frames.
    pub(crate) fn update(&mut self, t: f64, request: Option<f32>) {
        if t < self.previous {
            self.reset();
        }
        self.previous = t;
        if self.last_request != request {
            self.last_request = request;
            self.pitch = request.map(|target| {
                let from = self.pitch.map_or_else(
                    || -self.orbit(t).0.y.clamp(-1., 1.).asin().to_degrees(),
                    |p| p.at(&self.source.relay, t),
                );
                Pitch {
                    from,
                    to: target,
                    t,
                }
            });
        }
    }
    pub(crate) fn sample(&self, t: f64) -> Sky {
        let (sun, day) = if let Some(p) = self.pitch {
            let rad = p.at(&self.source.relay, t).to_radians();
            (Vec3::new(0., -rad.sin(), rad.cos()), 1.)
        } else {
            self.orbit(t)
        };
        self.light_sample(t, sun, day)
    }
    /// A scenic camera has its own exposure time. Never wind the campaign
    /// clock, weather state, or an active event relay forwards for a view.
    pub(crate) fn scenic(&self, t: f64, hour: f64) -> Sky {
        let (sun, day) = self.source.clock.orbit(hour);
        self.light_sample(t, sun, day)
    }
    fn light_sample(&self, t: f64, sun: Vec3, day: f32) -> Sky {
        let a = self.weather(t);
        let light = if day < 0.5 { -sun } else { sun };
        let clock = &self.source.clock;
        let sunset = (1. - sun.y.abs() * 3.6).clamp(0., 1.);
        let direct = Vec3::from(self.source.sun.color)
            * a.color
            * (a.brightness * self.source.sun.intensity * 0.2);
        let moon = Vec3::from(clock.moon_rgb) * clock.moon * 0.52;
        let base = Vec3::new(0.045, 0.078, 0.16);
        let warm = Vec3::ONE.lerp(Vec3::new(1.24, 0.49, 0.21), sunset);
        let key = moon.lerp(direct * warm, day);
        let noon = Vec3::ONE.lerp(a.color, 0.49) * (0.52 + 0.48 * a.brightness);
        let ambient = base.lerp(noon.lerp(Vec3::new(0.68, 0.4, 0.38) * noon, sunset), day);
        let dust = (a.dust * 2.).clamp(0., 1.);
        let cloud = (a.clouds + 0.5).clamp(0., 1.);
        let haze = Vec3::new(0.55, 0.715, 0.88)
            .lerp(Vec3::new(0.51, 0.56, 0.61), cloud)
            .lerp(Vec3::new(1.32, 0.83, 0.47), sunset * (1. - 0.6 * cloud))
            .lerp(Vec3::new(0.82, 0.46, 0.21), dust)
            * ambient;
        Sky {
            light,
            day,
            key,
            fog: (a.fog - 0.01).max(0.) * 0.069,
            ambient,
            cloud,
            wind: a.wind,
            wet: a.wet,
            puddles: a.puddles,
            rain: a.rain,
            snow: a.snow,
            dust,
            hail: a.hail,
            haze,
            aurora: f32::from(clock.aurora) * (1. - day) * (1. - cloud),
        }
    }

    /// Active Hyper weather profile index at timestamp `t` (resolving automatic gallery sweeps
    /// deterministically when `selected` is `None`).
    #[allow(dead_code)]
    pub(crate) fn active_weather_index(&self, t: f64) -> usize {
        if let Some(i) = self.selected {
            return i;
        }
        let profiles = &self.source.profiles;
        if profiles.is_empty() {
            return 0;
        }
        let period = profiles.iter().map(|p| p.duration).sum::<f64>();
        if period <= 0.0 || !period.is_finite() {
            return self.source.initial % profiles.len();
        }
        let mut offset = t.rem_euclid(period);
        let mut i = self.source.initial % profiles.len();
        for _ in 0..profiles.len() {
            if offset < profiles[i].duration {
                break;
            }
            offset -= profiles[i].duration;
            i = (i + 1) % profiles.len();
        }
        i
    }

    /// Bridge Hyper's active F4 weather state into Fernbank's Convergence
    /// [`foreplay_player::fernbank_world_fx::FernbankWorldFx`] without mutating Track H state.
    #[allow(dead_code)]
    pub(crate) fn sync_fernbank_world_fx(
        &self,
        fx: &mut foreplay_player::fernbank_world_fx::FernbankWorldFx,
        t: f64,
        dt: f32,
    ) {
        fx.set_weather_by_hyper_index(self.active_weather_index(t));
        fx.step_120hz(dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fernbank_world_fx_bridge_syncs_weather_without_mutating_hyper() {
        let make_profile = |name: &str| Profile {
            name: name.into(),
            fade: 2.0,
            duration: 30.0,
            fog: 0.1,
            clouds: 0.0,
            brightness: 1.0,
            color: [1.0, 1.0, 1.0],
            direction: [0.0, 1.0, 0.0],
            wind: 0.2,
            wet: 0.0,
            puddles: 0.0,
            rain: 0.0,
            snow: 0.0,
            dust: 0.0,
            offset: [0.0, 0.0],
        };
        let climate = Climate {
            schema: "foreplay.hyper_climate/1".into(),
            sun: Sun {
                direction: [0.0, 1.0, 0.0],
                intensity: 10.0,
                color: [1.0, 1.0, 1.0],
            },
            clock: Clock {
                day: 600.0,
                night: 300.0,
                dawn: 6.0,
                dusk: 18.0,
                elapsed: 0.0,
                angle: 45.0,
                epoch: [2000, 3, 21],
                update: 0.01,
                moon: 1.0,
                moon_rgb: [0.5, 0.6, 0.8],
                aurora: false,
                dawn_fade: 0.5,
                dusk_fade: 0.5,
            },
            profiles: vec![
                make_profile("Clear"),
                make_profile("Cloudy"),
                make_profile("PartlyCloudy"),
                make_profile("Overcast"),
                make_profile("RainStorm"),
                make_profile("SnowSquall"),
            ],
            initial: 0,
            relay: Relay {
                period: 0.01,
                increment: 0.01,
            },
        };
        let mut atmo = Atmosphere::new(climate);
        let mut fx = foreplay_player::fernbank_world_fx::FernbankWorldFx::default();

        // Advance F4 four times: index 0 -> 4 (RainStorm).
        for step in 1..=4 {
            atmo.next_weather(step as f64);
        }
        assert_eq!(atmo.active_weather_index(5.0), 4);
        let sky_before = atmo.sample(5.0);
        for _ in 0..500 {
            atmo.sync_fernbank_world_fx(&mut fx, 5.0, 1.0 / 120.0);
        }
        let sky_after = atmo.sample(5.0);
        assert_eq!(sky_before.wet.to_bits(), sky_after.wet.to_bits());
        assert_eq!(
            fx.current_preset,
            foreplay_render::atmosphere::WeatherPreset::RainStorm
        );
        assert!(fx.pbr_wetness() > 0.9);
    }
    #[test]
    fn relay_follows_timer_increments_and_canonical_pitch() {
        let r = Relay {
            period: 0.01,
            increment: 0.0025,
        };
        let p = Pitch {
            from: -45.,
            to: -1.,
            t: 2.,
        };
        assert_eq!(p.at(&r, 2.009), -45.);
        assert!((p.at(&r, 2.01) + 44.89).abs() < 0.00001);
        assert!((p.at(&r, 2.02) + 44.67055).abs() < 0.00001);
        assert_eq!(p.at(&r, 10.), -1.);
        let p = Pitch { to: -115., ..p };
        assert!((-115.0..-114.).contains(&p.at(&r, 6.)));
        assert_eq!(p.at(&r, 6.), p.at(&r, 4000.));
    }
    #[test]
    fn invalid_hours_and_oversize_manifests() {
        for s in ["24", "-0.1", "NaN", "inf", "sundown", ""] {
            assert!(Time::parse(s).is_err());
        }
        assert_eq!(Time::parse("0").unwrap(), Time::Hour(0.));
        assert!(Climate::parse(&vec![0; 65537]).is_err());
    }
    #[test]
    #[ignore = "requires local GDS climate export"]
    fn seasonal_clock_phases_and_all_mounted_weather() {
        let archive = std::path::PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap());
        let mut a = Atmosphere::open(&archive).unwrap();
        let clock = &a.source.clock;
        assert_eq!(clock.epoch, [2000, 3, 21]);
        for (s, h) in [
            (0., 6.5),
            (412.5, 12.),
            (862.5, 18.),
            (982.5, 0.),
            (1102.5, 6.),
            (1140., 6.5),
        ] {
            assert!(
                (clock.hour(s) - h).abs() < 1e-6,
                "{s} gives {}",
                clock.hour(s)
            );
        }
        let base = a.sample(0.);
        assert!(base.light.abs_diff_eq(
            Vec3::new(0.3319665, std::f32::consts::FRAC_1_SQRT_2, 0.6243382),
            1e-5
        ));
        let mut signatures = std::collections::BTreeSet::new();
        for name in a.names() {
            a.configure("cycle", Some(&name)).unwrap();
            let mut v = [f32::NAN; WORDS];
            let sky = a.sample(0.);
            sky.write(&mut v);
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(signatures.insert(v.map(f32::to_bits)));
            assert!(a.sample(982.5).day < 0.01);
            if name == "SandStorm" {
                assert!(sky.dust > 0.9 && sky.snow == 0.);
            }
        }
        a.configure("showcase", Some("clear")).unwrap();
        a.next_weather(1.);
        assert_eq!(a.sample(1.).rain, 0.);
        assert!((a.sample(3.5).rain - 0.4).abs() < 0.001);
        assert!((a.sample(6.).rain - 0.8).abs() < 0.001);
        a.next_weather(3.5);
        assert!((a.sample(3.5).rain - 0.4).abs() < 0.001);
        a.configure("cycle", Some("cycle")).unwrap();
        for t in (0..80000).step_by(71) {
            let v = a.sample(t as f64);
            assert!(v.light.is_normalized() && v.haze.is_finite() && v.key.is_finite());
        }
        a.update(0., Some(-1.));
        a.update(5., Some(-1.));
        assert!((a.sample(5.).light.y - 1f32.to_radians().sin()).abs() < 1e-6);
        a.next_time();
        a.update(6., Some(-1.));
        assert!(a.pitch.is_none());
        a.update(6.1, Some(-115.));
        assert!(a.sample(11.).light.z < 0.);
        a.update(0., None);
        assert!(a.pitch.is_none());
    }

    #[test]
    #[ignore = "requires local GDS climate export"]
    fn rejects_nonfinite_ambiguous_and_unbounded_inputs() {
        let path = std::path::PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap())
            .join("scene/climate.json");
        let mut root: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for (key, bad) in [
            ("/profiles/0/rain", "1.1"),
            ("/profiles/0/wind", "-1"),
            ("/profiles/0/duration", "0"),
            ("/profiles/1/name", "\"blizzard\""),
            ("/initial", "14"),
            ("/sun/direction/1", "0"),
            ("/clock/update", "0"),
            ("/relay/increment", "1e-30"),
        ] {
            let old = std::mem::replace(
                root.pointer_mut(key).unwrap(),
                serde_json::from_str(bad).unwrap(),
            );
            assert!(
                Climate::parse(&serde_json::to_vec(&root).unwrap()).is_err(),
                "{key}"
            );
            *root.pointer_mut(key).unwrap() = old;
        }
    }
}
