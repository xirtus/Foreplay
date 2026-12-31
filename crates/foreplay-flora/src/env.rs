// SPDX-License-Identifier: MPL-2.0
//! Time of day, seasons and weather: the light, sky, wind, wetness and snow
//! the renderer and audio read each frame.

use bevy_math::Vec3;

#[derive(Clone, Debug)]
pub struct Env {
    /// Hour of day, 0..24.
    pub hour: f32,
    /// Year phase: 0 spring equinox, 0.25 summer, 0.5 autumn, 0.75 winter.
    pub season: f32,
    /// Rain intensity 0..1 (snowfall when it's cold).
    pub rain: f32,
    /// Force snowfall regardless of season.
    pub snow_weather: bool,
    /// Ground wetness 0..1 (builds in rain, dries in sun).
    pub wetness: f32,
    /// Extra snow on the ground from snowfall, 0..1.
    pub snow_pack: f32,
    /// Wind direction (radians) and base strength.
    pub wind_dir: f32,
    pub wind: f32,
    /// How far the wind has carried the air (m, world x and z). Gusts move with it.
    pub drift: [f32; 2],
    /// Haze between the trees, 0 (clear air) to 1 (thick morning mist). Low sun and rain add to it.
    pub haze: f32,
    /// Seconds since start (animation clock).
    pub time: f32,
    /// Latitude in degrees (sun path).
    pub latitude: f32,
}

/// Metres per second of wind strength 1.
pub(crate) const MPS: f32 = 3.0;

impl Default for Env {
    fn default() -> Self {
        Self {
            hour: 10.0,
            season: 0.28,
            rain: 0.0,
            snow_weather: false,
            wetness: 0.0,
            snow_pack: 0.0,
            wind_dir: 0.6,
            wind: 1.0,
            drift: [0.0; 2],
            haze: 0.35,
            time: 0.0,
            latitude: 49.0,
        }
    }
}

/// Everything derived for one frame.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub sun_dir: Vec3,
    pub sun_intensity: f32,
    pub sun_col: Vec3,
    pub sky_col: Vec3,
    pub horizon_col: Vec3,
    pub cloudiness: f32,
    pub fog_col: Vec3,
    pub fog_density: f32,
    /// How much light the air under the trees scatters, per metre.
    pub haze: f32,
    pub exposure: f32,
    pub wind: [f32; 4],
    /// The travelling gusts: how far the air has moved (m, x and z), and how gusty it is, 0..1.
    pub gusts: [f32; 4],
    /// phase, deciduous leaf share, autumn colour, snow cover
    pub season: [f32; 4],
    /// rain, wetness, puddles, snowfall
    pub weather: [f32; 4],
    /// Fresh leaf litter on the ground 0..1.
    pub litter: f32,
    /// Falling leaves in the air 0..1.
    pub leaf_fall: f32,
    /// 0 night .. 1 day.
    pub daylight: f32,
    /// Animation clock (s).
    pub time: f32,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Env {
    /// Construct an environment aligned with a northern-hemisphere calendar day (`1..=365`,
    /// with day `80` = spring equinox `season = 0.0`), matching
    /// `foreplay_core::arbor_catalog::SpeciesDnaTable::evaluate_phenology`.
    #[must_use]
    pub fn from_day_of_year(day_of_year: u16) -> Self {
        let day = f32::from(day_of_year.clamp(1, 365));
        let season = ((day - 80.0) / 365.0).rem_euclid(1.0);
        Self {
            season,
            ..Self::default()
        }
    }

    /// Is precipitation snow right now?
    #[must_use]
    pub fn cold(&self) -> bool {
        let ph = self.season.rem_euclid(1.0);
        self.snow_weather || (ph > 0.73 && ph < 0.95)
    }

    /// Deciduous leaf share for a year phase.
    #[must_use]
    pub fn leaf_share(ph: f32) -> f32 {
        let ph = ph.rem_euclid(1.0);
        let bud = if ph > 0.97 {
            smooth(0.97, 1.08, ph)
        } else {
            smooth(-0.03, 0.08, ph)
        };
        bud * (1.0 - smooth(0.60, 0.74, ph))
    }

    /// Advance clocks, wetness and snow by `dt` seconds of play.
    pub fn step(&mut self, dt: f32) {
        self.time += dt;
        let light = self.light();
        let blown = light.wind[2] * MPS * dt;
        self.drift = [self.drift[0] + light.wind[0] * blown, self.drift[1] + light.wind[1] * blown];
        let precip = self.rain;
        if self.cold() {
            self.snow_pack = (self.snow_pack + precip * dt * 0.01).min(1.0);
        } else {
            self.wetness = (self.wetness + precip * dt * 0.03).min(1.0);
        }
        let dry = 0.002 + 0.006 * light.daylight * (1.0 - light.cloudiness);
        if precip < 0.05 {
            self.wetness = (self.wetness - dry * dt).max(0.0);
        }
        if !self.cold() {
            self.snow_pack = (self.snow_pack - dt * 0.004).max(0.0);
        }
    }

    #[must_use]
    pub fn light(&self) -> Light {
        let ph = self.season.rem_euclid(1.0);
        let decl = (23.44_f32).to_radians() * (ph * std::f32::consts::TAU).sin();
        let lat = self.latitude.to_radians();
        let ha = (self.hour - 12.0) * 15.0_f32.to_radians();
        let el = (lat.sin() * decl.sin() + lat.cos() * decl.cos() * ha.cos()).asin();
        let az = (-ha.sin()).atan2(decl.tan() * lat.cos() - lat.sin() * ha.cos());
        let mut sun = Vec3::new(az.sin() * el.cos(), el.sin(), -az.cos() * el.cos()).normalize();
        let cold = self.cold();
        let cloud = (self.rain * 1.1 + if self.snow_weather { 0.5 } else { 0.0 })
            .clamp(0.0, 1.0)
            .max(0.15);
        let day = smooth(-0.08, 0.12, sun.y);
        let mut sun_i = 3.4 * smooth(-0.04, 0.10, sun.y) * (1.0 - cloud * 0.82);
        let warm = smooth(0.0, 0.35, sun.y);
        let mut sun_col = Vec3::new(1.0, 0.42, 0.16).lerp(Vec3::new(1.0, 0.94, 0.86), warm);
        if sun.y < 0.0 {
            // moonlight from the opposite sky
            sun = Vec3::new(-sun.x, (-sun.y).max(0.25), -sun.z).normalize();
            sun_i = 0.09 * (1.0 - cloud * 0.7);
            sun_col = Vec3::new(0.55, 0.65, 1.0);
        }
        let clear_zenith = Vec3::new(0.10, 0.24, 0.62);
        let grey = Vec3::new(0.32, 0.35, 0.40);
        let mut sky = clear_zenith.lerp(grey, cloud) * (0.25 + 0.75 * day);
        let mut horizon = Vec3::new(0.62, 0.72, 0.85).lerp(Vec3::new(0.55, 0.58, 0.62), cloud)
            * (0.2 + 0.8 * day);
        let dusk = smooth(0.25, 0.0, sun.y.abs()) * day * (1.0 - cloud);
        horizon = horizon.lerp(Vec3::new(0.95, 0.55, 0.30), dusk * 0.6);
        let night = 1.0 - smooth(-0.15, 0.05, sun.y);
        sky = sky.lerp(Vec3::new(0.008, 0.012, 0.03), night);
        horizon = horizon.lerp(Vec3::new(0.02, 0.025, 0.05), night);
        if cold {
            horizon = horizon.lerp(Vec3::new(0.70, 0.74, 0.80) * (0.2 + 0.8 * day), 0.3);
        }
        let mist = smooth(0.25, 0.0, sun.y) * 0.4
            + if (self.hour - 7.0).abs() < 2.0 {
                0.6
            } else {
                0.0
            };
        let fog_density = 0.00018
            + self.rain * 0.0011
            + mist * 0.00035
            + if self.snow_weather { 0.0008 } else { 0.0 };
        let leaf = Self::leaf_share(ph);
        let autumn = if ph > 0.32 {
            smooth(0.42, 0.58, ph) * (1.0 - smooth(0.74, 0.80, ph))
        } else {
            0.0
        };
        let snow_season = smooth(0.74, 0.80, ph) * (1.0 - smooth(0.93, 0.99, ph));
        let snow = snow_season.max(self.snow_pack);
        let litter = if ph > 0.5 {
            smooth(0.56, 0.70, ph) * (1.0 - smooth(0.85, 1.0, ph) * 0.4)
        } else {
            (1.0 - smooth(0.0, 0.2, ph)) * 0.5
        };
        let leaf_fall = smooth(0.57, 0.63, ph) * (1.0 - smooth(0.70, 0.75, ph));
        let gust = 1.0 + 0.4 * (self.time * 0.11).sin() * (self.time * 0.037).sin();
        let wind_s =
            self.wind * gust * (1.0 + self.rain * 1.8 + if self.snow_weather { 0.6 } else { 0.0 });
        let rainfall = if cold { 0.0 } else { self.rain };
        let snowfall = if cold {
            self.rain.max(if self.snow_weather { 0.6 } else { 0.0 })
        } else {
            0.0
        };
        let puddles = smooth(0.3, 0.9, self.wetness);
        let exposure = 0.75 / (0.25 + 0.75 * sun_i / 3.4).max(0.12).powf(0.6);
        Light {
            sun_dir: sun,
            sun_intensity: sun_i,
            sun_col,
            sky_col: sky,
            horizon_col: horizon,
            cloudiness: cloud,
            fog_col: horizon * 0.9,
            fog_density,
            haze: 0.045 * (self.haze * (1.0 + 0.5 * mist) + 0.25 * self.rain).min(1.5),
            exposure,
            wind: [self.wind_dir.cos(), self.wind_dir.sin(), wind_s, gust],
            gusts: [self.drift[0], self.drift[1], 1.0, 0.0],
            season: [ph, leaf, autumn, snow],
            weather: [rainfall, self.wetness, puddles, snowfall],
            litter,
            leaf_fall,
            daylight: day,
            time: self.time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::arbor_catalog::{PhenologyStage, SpeciesDnaTable};

    #[test]
    fn peak_autumn_holds_full_foliage_and_exits_smoothly_into_winter() {
        for ph in [0.56, 0.58, 0.60] {
            assert!(
                (Env::leaf_share(ph) - 1.0).abs() < 1e-6,
                "peak autumn {ph} should keep 100% foliage, got {}",
                Env::leaf_share(ph)
            );
        }
        let peak = Env {
            season: 0.59,
            ..Env::default()
        }
        .light();
        assert!((peak.season[2] - 1.0).abs() < 1e-6, "autumn should peak at 1.0");
        assert!(peak.leaf_fall > 0.0, "gentle leaf fall begins at peak autumn");

        // Verify smooth winter exit with no hard cliff at 0.75
        let before = Env {
            season: 0.745,
            ..Env::default()
        }
        .light();
        let after = Env {
            season: 0.755,
            ..Env::default()
        }
        .light();
        assert!(
            (before.season[2] - after.season[2]).abs() < 0.20,
            "autumn snapped across 0.75: {} -> {}",
            before.season[2],
            after.season[2]
        );
        let winter = Env {
            season: 0.81,
            ..Env::default()
        };
        assert!(winter.cold());
        assert_eq!(winter.light().season[2], 0.0);
        assert_eq!(Env::leaf_share(0.75), 0.0);

        let late_autumn = Env {
            season: 0.72,
            ..Env::default()
        };
        assert!(!late_autumn.cold(), "0.72 should not yet trigger cold()");
    }

    #[test]
    fn from_day_of_year_aligns_equinox_peak_autumn_and_arbor_catalog() {
        let equinox = Env::from_day_of_year(80);
        assert!(equinox.season.abs() < 1e-6);

        let summer = Env::from_day_of_year(172);
        assert!((summer.season - 0.252).abs() < 0.01);
        assert!(!summer.cold());
        let summer_l = summer.light();
        assert!((summer_l.season[1] - 1.0).abs() < 1e-6);
        assert_eq!(summer_l.season[2], 0.0);

        let tbl = SpeciesDnaTable::embedded();
        let peak_autumn = Env::from_day_of_year(295);
        let autumn_l = peak_autumn.light();
        let cat_autumn = tbl
            .evaluate_phenology(1455, 295, 42)
            .expect("phenology 1455");
        assert_eq!(cat_autumn.stage, PhenologyStage::Fall);
        assert!((autumn_l.season[1] - 1.0).abs() < 1e-6);
        assert!((autumn_l.season[2] - 1.0).abs() < 1e-6);

        let winter = Env::from_day_of_year(15);
        let winter_l = winter.light();
        let cat_winter = tbl
            .evaluate_phenology(1455, 15, 42)
            .expect("phenology 1455");
        assert!(winter.cold());
        assert!(winter_l.season[3] > 0.8 && cat_winter.weather.snow > 0.5);
        assert_eq!(winter_l.season[1], 0.0);
    }
}
