// SPDX-License-Identifier: MPL-2.0
//! Unified world calendar, day/night cycle, weather transitions, and region volumes (`foreplay-sim`).
//!
//! Provides deterministic 120 Hz Bevy `0.20` ECS systems for:
//! - **Time Manager & Day/Night Cycle**: [`Season`], [`DayPhase`], [`WorldCalendar`] with
//!   rational fixed-point `tick_scale`, solar elevation, lunar phase, ambient lux, and one-shot /
//!   recurring [`CalendarAlarm`]s.
//! - **Weather System**: [`WeatherKind`], [`BiomeWeatherProfile`] with deterministic Markov
//!   transition matrix, [`WeatherState`] interpolating `current -> target` over `transition_ticks`
//!   and exposing gameplay modifiers.
//! - **Region Manager**: [`RegionId`], [`RegionShape`] (`Sphere` | `Aabb`), [`RegionDef`],
//!   [`RegionMembership`], and [`RegionRegistry`] supporting nested/overlapping priority regions
//!   with enter/exit/discover events.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use bevy_ecs::prelude::{Component, Entity, Query, Res, ResMut, Resource, World};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::causal_ecs::CausalEnvResource;
use crate::clock::{DEFAULT_SIM_HZ, SimClock, SimRng};
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::finite_math::{clamp_finite_f32, finite_nonneg_f32, sanitize_f32};
use crate::ids::{StableEntityIndex, StableSimId, TagId};

/// Maximum per-day rollover events emitted from a single [`WorldCalendar::advance_game_seconds`] call.
const MAX_DAY_ROLLOVER_EVENTS_PER_ADVANCE: u64 = 64;

/// Maximum recurring alarm events emitted per alarm in a single evaluation pass.
const MAX_RECURRING_ALARM_EVENTS_PER_EVAL: u64 = 64;

/// Computes the calendar `(year, month, day)` after advancing `days_delta` days in O(1) modular arithmetic.
#[inline]
fn advance_calendar_date_o1(
    year: u32,
    month: u8,
    day: u8,
    days_delta: u64,
    days_per_month: u8,
    months_per_year: u8,
) -> (u32, u8, u8) {
    let dpm = u128::from(days_per_month.max(1));
    let mpy = u128::from(months_per_year.max(1));
    let day0 = u128::from(day.saturating_sub(1));
    let total_day0 = day0 + u128::from(days_delta);
    let months_added = total_day0 / dpm;
    let new_day = ((total_day0 % dpm) + 1) as u8;
    let month0 = u128::from(month.saturating_sub(1));
    let total_month0 = month0 + months_added;
    let years_added = total_month0 / mpy;
    let new_month = ((total_month0 % mpy) + 1) as u8;
    let new_year = year.saturating_add(u32::try_from(years_added).unwrap_or(u32::MAX));
    (new_year, new_month, new_day)
}

/// Number of seconds in one standard 24-hour simulation day.
pub const SECONDS_PER_DAY: u32 = 86_400;

/// Default number of days per month.
pub const DEFAULT_DAYS_PER_MONTH: u8 = 30;

/// Default number of months per year.
pub const DEFAULT_MONTHS_PER_YEAR: u8 = 12;

/// Default lunar cycle length in days.
pub const DEFAULT_LUNAR_CYCLE_DAYS: u32 = 28;

mod vec3_serde {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(deserializer)?;
        Ok(Vec3::new(x, y, z))
    }
}

/// Interned biome identifier used by weather profiles and regions.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct BiomeId(pub u32);

/// Unique region volume identifier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RegionId(pub u32);

/// Calendar season affecting solar elevation and seasonal transitions.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum Season {
    #[default]
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    /// Returns the season corresponding to a 1-based month (`1..=months_per_year`).
    #[must_use]
    pub fn from_month(month: u8, months_per_year: u8) -> Self {
        let total = u16::from(months_per_year.max(4));
        let m0 = u16::from(month.saturating_sub(1)) % total;
        let quarter = (m0 * 4) / total;
        match quarter {
            0 => Self::Spring,
            1 => Self::Summer,
            2 => Self::Autumn,
            _ => Self::Winter,
        }
    }

    /// Seasonal solar elevation bias in sine space.
    #[must_use]
    pub const fn solar_sin_bias(self) -> f64 {
        match self {
            Self::Spring | Self::Autumn => 0.0,
            Self::Summer => 0.18,
            Self::Winter => -0.18,
        }
    }

    /// Seasonal ambient temperature offset in degrees Celsius.
    #[must_use]
    pub const fn temp_offset_c(self) -> f32 {
        match self {
            Self::Spring => 0.0,
            Self::Summer => 6.0,
            Self::Autumn => -1.0,
            Self::Winter => -10.0,
        }
    }
}

/// Time-of-day lighting phase derived from solar elevation and hour of day.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DayPhase {
    #[default]
    Dawn,
    Day,
    Dusk,
    Night,
}

/// Rational time-scale multiplier (`numerator / denominator` game-seconds per real-time second).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimeScale {
    pub numerator: u32,
    pub denominator: u32,
}

impl Default for TimeScale {
    fn default() -> Self {
        Self::new(1, 1)
    }
}

impl TimeScale {
    /// Creates a rational time scale, clamping `denominator >= 1`.
    #[must_use]
    pub const fn new(numerator: u32, denominator: u32) -> Self {
        Self {
            numerator,
            denominator: if denominator == 0 { 1 } else { denominator },
        }
    }

    /// Creates a scale such that one 24-hour in-game day lasts `real_seconds` real seconds.
    #[must_use]
    pub const fn for_day_length_secs(real_seconds: u32) -> Self {
        let den = if real_seconds == 0 { 1 } else { real_seconds };
        Self::new(SECONDS_PER_DAY, den)
    }
}

/// Schedule rule for a [`CalendarAlarm`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlarmSchedule {
    /// Fires once when `total_game_seconds >= trigger_at_game_secs`.
    OneShot { trigger_at_game_secs: u64 },
    /// Fires repeatedly every `interval_secs` seconds starting at `next_trigger_game_secs`.
    Recurring {
        next_trigger_game_secs: u64,
        interval_secs: u64,
    },
    /// Fires once per day when `second_of_day >= target_second_of_day`.
    Daily {
        target_second_of_day: u32,
        last_fired_day_index: Option<u64>,
    },
}

/// Scheduled world calendar alarm (one-shot, interval-recurring, or daily).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarAlarm {
    pub id: u64,
    pub tag: u32,
    pub schedule: AlarmSchedule,
    pub enabled: bool,
}

/// Deterministic world calendar, astronomical lighting, and alarm resource (default 120 Hz).
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldCalendar {
    pub tick_scale: TimeScale,
    pub sim_hz: u32,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    pub second_of_day: u32,
    pub subsecond_accum: u64,
    pub total_game_seconds: u64,
    pub days_per_month: u8,
    pub months_per_year: u8,
    pub lunar_cycle_days: u32,
    pub solar_elevation_rad: f32,
    pub moon_phase: f32,
    pub ambient_lux: f32,
    pub day_phase: DayPhase,
    pub season: Season,
    pub next_alarm_id: u64,
    pub alarms: Vec<CalendarAlarm>,
}

impl Default for WorldCalendar {
    fn default() -> Self {
        let mut cal = Self {
            tick_scale: TimeScale::default(),
            sim_hz: DEFAULT_SIM_HZ,
            year: 1,
            month: 1,
            day: 1,
            second_of_day: 6 * 3600,
            subsecond_accum: 0,
            total_game_seconds: 6 * 3600,
            days_per_month: DEFAULT_DAYS_PER_MONTH,
            months_per_year: DEFAULT_MONTHS_PER_YEAR,
            lunar_cycle_days: DEFAULT_LUNAR_CYCLE_DAYS,
            solar_elevation_rad: 0.0,
            moon_phase: 0.0,
            ambient_lux: 0.0,
            day_phase: DayPhase::Dawn,
            season: Season::Spring,
            next_alarm_id: 1,
            alarms: Vec::new(),
        };
        cal.recompute_astronomy();
        cal
    }
}

impl WorldCalendar {
    /// Creates a new calendar initialized at Year `1`, Month `1`, Day `1`, at `second_of_day`.
    #[must_use]
    pub fn new(second_of_day: u32, tick_scale: TimeScale) -> Self {
        let clamped_sec = second_of_day % SECONDS_PER_DAY;
        let mut cal = Self {
            tick_scale,
            second_of_day: clamped_sec,
            total_game_seconds: u64::from(clamped_sec),
            ..Self::default()
        };
        cal.recompute_astronomy();
        cal
    }

    /// Returns the 0-based day count elapsed since Year 1, Month 1, Day 1.
    #[must_use]
    pub const fn total_days(&self) -> u64 {
        self.total_game_seconds / (SECONDS_PER_DAY as u64)
    }

    /// Returns the continuous second of day including sub-second rational progress.
    #[must_use]
    pub fn exact_second_of_day(&self) -> f64 {
        let units_per_sec =
            u64::from(self.sim_hz.max(1)) * u64::from(self.tick_scale.denominator.max(1));
        let frac = (self.subsecond_accum as f64) / (units_per_sec as f64);
        f64::from(self.second_of_day) + frac
    }

    /// Schedules a new [`CalendarAlarm`] and returns its unique alarm ID.
    pub fn schedule_alarm(&mut self, tag: u32, mut schedule: AlarmSchedule) -> u64 {
        if let AlarmSchedule::Daily {
            target_second_of_day,
            last_fired_day_index,
        } = &mut schedule
            && last_fired_day_index.is_none()
            && self.second_of_day > (*target_second_of_day).min(SECONDS_PER_DAY - 1)
        {
            *last_fired_day_index = Some(self.total_days());
        }
        let id = self.next_alarm_id;
        self.next_alarm_id = self.next_alarm_id.wrapping_add(1);
        self.alarms.push(CalendarAlarm {
            id,
            tag,
            schedule,
            enabled: true,
        });
        id
    }

    /// Cancels an alarm by ID. Returns `true` if removed.
    pub fn cancel_alarm(&mut self, alarm_id: u64) -> bool {
        let before = self.alarms.len();
        self.alarms.retain(|a| a.id != alarm_id);
        self.alarms.len() != before
    }

    /// Recomputes `season`, `solar_elevation_rad`, `moon_phase`, `day_phase`, and `ambient_lux`.
    pub fn recompute_astronomy(&mut self) {
        self.season = Season::from_month(self.month, self.months_per_year);

        let sec_f64 = self.exact_second_of_day();
        let day_frac = (sec_f64 / f64::from(SECONDS_PER_DAY)).rem_euclid(1.0);
        let hour_angle = day_frac * 2.0 * PI - PI;
        let sin_elev = (0.85 * hour_angle.cos() + self.season.solar_sin_bias()).clamp(-1.0, 1.0);
        let elev = sin_elev.asin();
        self.solar_elevation_rad = elev as f32;

        let lunar_days = f64::from(self.lunar_cycle_days.max(1));
        let continuous_days = (self.total_days() as f64) + day_frac;
        self.moon_phase = ((continuous_days / lunar_days).rem_euclid(1.0)) as f32;

        const DAWN_START_RAD: f64 = -0.105;
        const DAY_START_RAD: f64 = 0.14;
        self.day_phase = if elev >= DAY_START_RAD {
            DayPhase::Day
        } else if elev >= DAWN_START_RAD {
            if day_frac < 0.5 {
                DayPhase::Dawn
            } else {
                DayPhase::Dusk
            }
        } else {
            DayPhase::Night
        };

        let moon_fullness = 1.0 - (2.0 * f64::from(self.moon_phase) - 1.0).abs();
        let night_lux = 0.05 + 0.35 * moon_fullness;
        let lux = if elev >= DAY_START_RAD {
            let t = ((elev - DAY_START_RAD) / (1.1 - DAY_START_RAD)).clamp(0.0, 1.0);
            400.0 + 99_600.0 * t.powf(1.25)
        } else if elev >= DAWN_START_RAD {
            let t = ((elev - DAWN_START_RAD) / (DAY_START_RAD - DAWN_START_RAD)).clamp(0.0, 1.0);
            night_lux + (400.0 - night_lux) * (t * t)
        } else {
            night_lux
        };
        self.ambient_lux = lux as f32;
    }

    /// Advances the calendar by one fixed simulation tick at `hz`, emitting calendar/alarm events.
    pub fn step_tick(&mut self, hz: u32, events: &mut Vec<WorldEnvEvent>) {
        self.sim_hz = hz.max(1);
        let units_per_sec = u64::from(self.sim_hz) * u64::from(self.tick_scale.denominator.max(1));
        self.subsecond_accum += u64::from(self.tick_scale.numerator);
        let whole_secs = self.subsecond_accum / units_per_sec;
        self.subsecond_accum %= units_per_sec;

        if whole_secs > 0 {
            self.advance_game_seconds(whole_secs, events);
        } else {
            let prev_phase = self.day_phase;
            self.recompute_astronomy();
            if self.day_phase != prev_phase {
                events.push(WorldEnvEvent::DayPhaseChanged {
                    from: prev_phase,
                    to: self.day_phase,
                });
            }
        }
    }

    /// Advances the calendar by `whole_secs` whole game seconds, handling rollovers and alarms.
    pub fn advance_game_seconds(&mut self, whole_secs: u64, events: &mut Vec<WorldEnvEvent>) {
        if whole_secs == 0 {
            return;
        }
        let prev_phase = self.day_phase;
        let prev_season = self.season;

        self.total_game_seconds = self.total_game_seconds.saturating_add(whole_secs);
        let sec_sum = u64::from(self.second_of_day).saturating_add(whole_secs);
        let days_crossed = sec_sum / u64::from(SECONDS_PER_DAY);
        self.second_of_day = (sec_sum % u64::from(SECONDS_PER_DAY)) as u32;

        if days_crossed > 0 {
            if days_crossed <= MAX_DAY_ROLLOVER_EVENTS_PER_ADVANCE {
                for _ in 0..days_crossed {
                    let (y, m, d) = advance_calendar_date_o1(
                        self.year,
                        self.month,
                        self.day,
                        1,
                        self.days_per_month,
                        self.months_per_year,
                    );
                    self.year = y;
                    self.month = m;
                    self.day = d;
                    let new_season = Season::from_month(self.month, self.months_per_year);
                    events.push(WorldEnvEvent::DayRolledOver {
                        year: self.year,
                        month: self.month,
                        day: self.day,
                        season: new_season,
                    });
                }
            } else {
                let (y, m, d) = advance_calendar_date_o1(
                    self.year,
                    self.month,
                    self.day,
                    days_crossed,
                    self.days_per_month,
                    self.months_per_year,
                );
                self.year = y;
                self.month = m;
                self.day = d;
                let new_season = Season::from_month(self.month, self.months_per_year);
                events.push(WorldEnvEvent::DayRolledOver {
                    year: self.year,
                    month: self.month,
                    day: self.day,
                    season: new_season,
                });
            }
        }

        self.recompute_astronomy();

        if self.season != prev_season {
            events.push(WorldEnvEvent::SeasonChanged {
                from: prev_season,
                to: self.season,
            });
        }
        if self.day_phase != prev_phase {
            events.push(WorldEnvEvent::DayPhaseChanged {
                from: prev_phase,
                to: self.day_phase,
            });
        }

        self.evaluate_alarms(events);
    }

    fn evaluate_alarms(&mut self, events: &mut Vec<WorldEnvEvent>) {
        let now_secs = self.total_game_seconds;
        let current_day = self.total_days();
        let current_sod = self.second_of_day;

        let mut remove_indices = Vec::new();

        for (idx, alarm) in self.alarms.iter_mut().enumerate() {
            if !alarm.enabled {
                continue;
            }
            match &mut alarm.schedule {
                AlarmSchedule::OneShot {
                    trigger_at_game_secs,
                } => {
                    if now_secs >= *trigger_at_game_secs {
                        alarm.enabled = false;
                        events.push(WorldEnvEvent::CalendarAlarmFired {
                            alarm_id: alarm.id,
                            tag: alarm.tag,
                            game_seconds: now_secs,
                        });
                        remove_indices.push(idx);
                    }
                }
                AlarmSchedule::Recurring {
                    next_trigger_game_secs,
                    interval_secs,
                } => {
                    let step = (*interval_secs).max(1);
                    if now_secs >= *next_trigger_game_secs {
                        let gap = now_secs - *next_trigger_game_secs;
                        let intervals_elapsed = gap / step;
                        let total_fires = intervals_elapsed.saturating_add(1);
                        if total_fires <= MAX_RECURRING_ALARM_EVENTS_PER_EVAL {
                            let mut trigger = *next_trigger_game_secs;
                            for _ in 0..total_fires {
                                events.push(WorldEnvEvent::CalendarAlarmFired {
                                    alarm_id: alarm.id,
                                    tag: alarm.tag,
                                    game_seconds: trigger,
                                });
                                match trigger.checked_add(step) {
                                    Some(next) => trigger = next,
                                    None => {
                                        trigger = u64::MAX;
                                        alarm.enabled = false;
                                        break;
                                    }
                                }
                            }
                            *next_trigger_game_secs = trigger;
                        } else {
                            let last_fire = *next_trigger_game_secs
                                + intervals_elapsed.saturating_mul(step);
                            events.push(WorldEnvEvent::CalendarAlarmFired {
                                alarm_id: alarm.id,
                                tag: alarm.tag,
                                game_seconds: last_fire,
                            });
                            match last_fire.checked_add(step) {
                                Some(next) => *next_trigger_game_secs = next,
                                None => {
                                    *next_trigger_game_secs = u64::MAX;
                                    alarm.enabled = false;
                                }
                            }
                        }
                    }
                }
                AlarmSchedule::Daily {
                    target_second_of_day,
                    last_fired_day_index,
                } => {
                    let target = (*target_second_of_day).min(SECONDS_PER_DAY - 1);
                    let already_fired_today = *last_fired_day_index == Some(current_day);
                    if !already_fired_today && current_sod >= target {
                        *last_fired_day_index = Some(current_day);
                        events.push(WorldEnvEvent::CalendarAlarmFired {
                            alarm_id: alarm.id,
                            tag: alarm.tag,
                            game_seconds: now_secs,
                        });
                    }
                }
            }
        }

        for idx in remove_indices.into_iter().rev() {
            self.alarms.remove(idx);
        }
    }
}

/// Weather states supported by the simulation and Markov profiles.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum WeatherKind {
    #[default]
    Clear,
    PartlyCloudy,
    Cloudy,
    Overcast,
    Foggy,
    LightRain,
    Rainy,
    Storm,
    Blizzard,
    SandStorm,
}

impl WeatherKind {
    pub const COUNT: usize = 10;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Clear,
        Self::PartlyCloudy,
        Self::Cloudy,
        Self::Overcast,
        Self::Foggy,
        Self::LightRain,
        Self::Rainy,
        Self::Storm,
        Self::Blizzard,
        Self::SandStorm,
    ];

    /// Returns the fixed `[0..COUNT)` matrix index for `self`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Clear => 0,
            Self::PartlyCloudy => 1,
            Self::Cloudy => 2,
            Self::Overcast => 3,
            Self::Foggy => 4,
            Self::LightRain => 5,
            Self::Rainy => 6,
            Self::Storm => 7,
            Self::Blizzard => 8,
            Self::SandStorm => 9,
        }
    }

    /// Converts an index in `0..COUNT` back to [`WeatherKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < Self::COUNT {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    /// Returns baseline gameplay modifiers for `self` relative to `base_temp_c`.
    #[must_use]
    pub const fn baseline_modifiers(self, base_temp_c: f32) -> WeatherModifiers {
        let (wetness_rate, visibility_mult, hearing_noise_floor, wind_speed, temp_delta) =
            match self {
                Self::Clear => (0.0, 1.0, 0.0, 2.0, 2.0),
                Self::PartlyCloudy => (0.0, 0.95, 0.02, 4.0, 1.0),
                Self::Cloudy => (0.0, 0.85, 0.05, 6.0, 0.0),
                Self::Overcast => (0.0, 0.72, 0.10, 8.0, -1.5),
                Self::Foggy => (0.05, 0.25, 0.08, 1.5, -2.0),
                Self::LightRain => (0.25, 0.70, 0.25, 9.0, -3.0),
                Self::Rainy => (0.65, 0.52, 0.50, 14.0, -5.0),
                Self::Storm => (1.0, 0.35, 0.85, 24.0, -7.0),
                Self::Blizzard => (0.35, 0.20, 0.75, 28.0, -18.0),
                Self::SandStorm => (0.0, 0.18, 0.80, 26.0, 6.0),
            };
        WeatherModifiers {
            wetness_rate,
            visibility_mult,
            hearing_noise_floor,
            wind_speed,
            ambient_temp_c: base_temp_c + temp_delta,
        }
    }
}

/// Interpolated gameplay-facing weather parameters consumed by survival, AI perception, and audio.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherModifiers {
    pub wetness_rate: f32,
    pub visibility_mult: f32,
    pub hearing_noise_floor: f32,
    pub wind_speed: f32,
    pub ambient_temp_c: f32,
}

impl Default for WeatherModifiers {
    fn default() -> Self {
        WeatherKind::Clear.baseline_modifiers(20.0)
    }
}

impl WeatherModifiers {
    /// Linearly interpolates all weather modifiers between `a` and `b` at `t` in `0.0..=1.0`.
    #[must_use]
    pub fn lerp(a: Self, b: Self, t: f32) -> Self {
        let u = clamp_finite_f32(t, 0.0, 1.0, 0.0);
        let lerp_field = |x: f32, y: f32, fallback: f32| {
            let sx = sanitize_f32(x, fallback);
            let sy = sanitize_f32(y, fallback);
            sanitize_f32(sx + (sy - sx) * u, fallback)
        };
        Self {
            wetness_rate: finite_nonneg_f32(lerp_field(a.wetness_rate, b.wetness_rate, 0.0)),
            visibility_mult: finite_nonneg_f32(lerp_field(
                a.visibility_mult,
                b.visibility_mult,
                1.0,
            )),
            hearing_noise_floor: finite_nonneg_f32(lerp_field(
                a.hearing_noise_floor,
                b.hearing_noise_floor,
                0.0,
            )),
            wind_speed: finite_nonneg_f32(lerp_field(a.wind_speed, b.wind_speed, 0.0)),
            ambient_temp_c: lerp_field(a.ambient_temp_c, b.ambient_temp_c, 20.0),
        }
    }
}

/// Biome-specific Markov chain weather transition profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeWeatherProfile {
    pub biome_id: BiomeId,
    pub base_temp_c: f32,
    pub min_hold_ticks: u32,
    pub max_hold_ticks: u32,
    pub default_transition_ticks: u32,
    /// Row-major weights `[from_kind][to_kind]`. Normalized automatically when sampling.
    pub transition_matrix: [[f32; WeatherKind::COUNT]; WeatherKind::COUNT],
}

impl Default for BiomeWeatherProfile {
    fn default() -> Self {
        Self::temperate(BiomeId(0))
    }
}

impl BiomeWeatherProfile {
    /// Creates a temperate forest/grassland Markov weather profile.
    #[must_use]
    pub fn temperate(biome_id: BiomeId) -> Self {
        let mut m = [[0.0_f32; WeatherKind::COUNT]; WeatherKind::COUNT];
        m[WeatherKind::Clear.index()] = [0.55, 0.25, 0.12, 0.03, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0];
        m[WeatherKind::PartlyCloudy.index()] =
            [0.30, 0.35, 0.20, 0.05, 0.03, 0.07, 0.0, 0.0, 0.0, 0.0];
        m[WeatherKind::Cloudy.index()] = [0.10, 0.20, 0.30, 0.20, 0.05, 0.12, 0.03, 0.0, 0.0, 0.0];
        m[WeatherKind::Overcast.index()] =
            [0.03, 0.08, 0.22, 0.28, 0.07, 0.18, 0.11, 0.03, 0.0, 0.0];
        m[WeatherKind::Foggy.index()] = [0.25, 0.25, 0.15, 0.10, 0.20, 0.05, 0.0, 0.0, 0.0, 0.0];
        m[WeatherKind::LightRain.index()] =
            [0.05, 0.10, 0.18, 0.17, 0.05, 0.25, 0.16, 0.04, 0.0, 0.0];
        m[WeatherKind::Rainy.index()] = [0.02, 0.05, 0.10, 0.15, 0.03, 0.25, 0.25, 0.15, 0.0, 0.0];
        m[WeatherKind::Storm.index()] = [0.02, 0.03, 0.08, 0.12, 0.0, 0.20, 0.35, 0.20, 0.0, 0.0];
        m[WeatherKind::Blizzard.index()] =
            [0.10, 0.10, 0.25, 0.30, 0.10, 0.05, 0.0, 0.0, 0.10, 0.0];
        m[WeatherKind::SandStorm.index()] =
            [0.35, 0.25, 0.20, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.05];

        Self {
            biome_id,
            base_temp_c: 18.0,
            min_hold_ticks: 120 * 30,
            max_hold_ticks: 120 * 120,
            default_transition_ticks: 120 * 10,
            transition_matrix: m,
        }
    }

    /// Creates an arid desert Markov weather profile favoring Clear and SandStorm.
    #[must_use]
    pub fn desert(biome_id: BiomeId) -> Self {
        let mut m = [[0.0_f32; WeatherKind::COUNT]; WeatherKind::COUNT];
        for row in &mut m {
            row[WeatherKind::Clear.index()] = 0.65;
            row[WeatherKind::PartlyCloudy.index()] = 0.20;
            row[WeatherKind::SandStorm.index()] = 0.15;
        }
        Self {
            biome_id,
            base_temp_c: 34.0,
            min_hold_ticks: 120 * 30,
            max_hold_ticks: 120 * 90,
            default_transition_ticks: 120 * 8,
            transition_matrix: m,
        }
    }

    /// Creates an arctic tundra Markov weather profile favoring Overcast, Foggy, and Blizzard.
    #[must_use]
    pub fn arctic(biome_id: BiomeId) -> Self {
        let mut m = [[0.0_f32; WeatherKind::COUNT]; WeatherKind::COUNT];
        for row in &mut m {
            row[WeatherKind::Clear.index()] = 0.15;
            row[WeatherKind::Overcast.index()] = 0.30;
            row[WeatherKind::Foggy.index()] = 0.20;
            row[WeatherKind::Blizzard.index()] = 0.35;
        }
        Self {
            biome_id,
            base_temp_c: -12.0,
            min_hold_ticks: 120 * 25,
            max_hold_ticks: 120 * 100,
            default_transition_ticks: 120 * 10,
            transition_matrix: m,
        }
    }

    /// Deterministically samples the next [`WeatherKind`] from row `current` using `rng`.
    #[must_use]
    pub fn sample_next(&self, current: WeatherKind, rng: &mut SimRng) -> WeatherKind {
        let row = &self.transition_matrix[current.index()];
        let total: f64 = row
            .iter()
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .map(f64::from)
            .sum();
        if total <= 0.0 {
            return current;
        }
        let mut threshold = rng.next_f64() * total;
        for (idx, &weight) in row.iter().enumerate() {
            if weight.is_finite() && weight > 0.0 {
                let w = f64::from(weight);
                if threshold < w {
                    return WeatherKind::from_index(idx).unwrap_or(current);
                }
                threshold -= w;
            }
        }
        WeatherKind::from_index(
            row.iter()
                .rposition(|&w| w.is_finite() && w > 0.0)
                .unwrap_or_else(|| current.index()),
        )
        .unwrap_or(current)
    }
}

/// Resource mapping [`BiomeId`] to [`BiomeWeatherProfile`].
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeWeatherCatalog {
    pub profiles: BTreeMap<BiomeId, BiomeWeatherProfile>,
}

impl Default for BiomeWeatherCatalog {
    fn default() -> Self {
        let mut profiles = BTreeMap::new();
        profiles.insert(BiomeId(0), BiomeWeatherProfile::temperate(BiomeId(0)));
        Self { profiles }
    }
}

impl BiomeWeatherCatalog {
    /// Registers or replaces a biome weather profile.
    pub fn register(&mut self, mut profile: BiomeWeatherProfile) {
        profile.base_temp_c = sanitize_f32(profile.base_temp_c, 18.0);
        self.profiles.insert(profile.biome_id, profile);
    }

    /// Returns the registered profile for `biome_id`, or `None`.
    #[must_use]
    pub fn get(&self, biome_id: BiomeId) -> Option<&BiomeWeatherProfile> {
        self.profiles.get(&biome_id)
    }
}

/// Authoritative weather interpolation and Markov scheduling resource.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherState {
    pub current: WeatherKind,
    pub target: WeatherKind,
    pub transition_ticks: u32,
    pub transition_elapsed_ticks: u32,
    pub hold_remaining_ticks: u32,
    pub active_biome: BiomeId,
    pub override_weather: Option<WeatherKind>,
    pub modifiers: WeatherModifiers,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self::new(WeatherKind::Clear, BiomeId(0), 120 * 60)
    }
}

impl WeatherState {
    /// Creates a new [`WeatherState`] starting steady at `initial`.
    #[must_use]
    pub fn new(initial: WeatherKind, biome: BiomeId, hold_ticks: u32) -> Self {
        Self {
            current: initial,
            target: initial,
            transition_ticks: 0,
            transition_elapsed_ticks: 0,
            hold_remaining_ticks: hold_ticks,
            active_biome: biome,
            override_weather: None,
            modifiers: initial.baseline_modifiers(18.0),
        }
    }

    /// Initiates a smooth transition from the current state to `next` over `duration_ticks`.
    pub fn begin_transition(
        &mut self,
        next: WeatherKind,
        duration_ticks: u32,
        events: &mut Vec<WorldEnvEvent>,
    ) {
        if self.target == next && (self.current != next || duration_ticks == 0) {
            return;
        }
        let from = self.current;
        if duration_ticks == 0 || from == next {
            self.current = next;
            self.target = next;
            self.transition_ticks = 0;
            self.transition_elapsed_ticks = 0;
            if from != next {
                events.push(WorldEnvEvent::WeatherChanged { from, to: next });
            }
            return;
        }
        self.target = next;
        self.transition_ticks = duration_ticks;
        self.transition_elapsed_ticks = 0;
        events.push(WorldEnvEvent::WeatherTransitionStarted {
            from,
            to: next,
            duration_ticks,
        });
    }

    /// Advances weather transitions and Markov rolls by one tick.
    pub fn step_tick(
        &mut self,
        profile: &BiomeWeatherProfile,
        season: Season,
        rng: &mut SimRng,
        events: &mut Vec<WorldEnvEvent>,
    ) {
        if let Some(forced) = self.override_weather
            && self.target != forced
        {
            self.begin_transition(forced, profile.default_transition_ticks, events);
        }

        if self.current != self.target {
            self.transition_elapsed_ticks = self.transition_elapsed_ticks.saturating_add(1);
            let denom = self.transition_ticks.max(1) as f32;
            let alpha = (self.transition_elapsed_ticks as f32 / denom).clamp(0.0, 1.0);
            let base_temp = sanitize_f32(profile.base_temp_c, 18.0) + season.temp_offset_c();
            self.modifiers = WeatherModifiers::lerp(
                self.current.baseline_modifiers(base_temp),
                self.target.baseline_modifiers(base_temp),
                alpha,
            );

            if self.transition_elapsed_ticks >= self.transition_ticks {
                let from = self.current;
                self.current = self.target;
                self.transition_ticks = 0;
                self.transition_elapsed_ticks = 0;
                self.modifiers = self.current.baseline_modifiers(base_temp);
                events.push(WorldEnvEvent::WeatherChanged {
                    from,
                    to: self.current,
                });
            }
            return;
        }

        let base_temp = sanitize_f32(profile.base_temp_c, 18.0) + season.temp_offset_c();
        self.modifiers = self.current.baseline_modifiers(base_temp);

        if self.override_weather.is_some() {
            return;
        }

        if self.hold_remaining_ticks > 0 {
            self.hold_remaining_ticks -= 1;
        }
        if self.hold_remaining_ticks == 0 {
            let next = profile.sample_next(self.current, rng);
            let min_h = profile.min_hold_ticks.max(1);
            let max_h = profile.max_hold_ticks.max(min_h.saturating_add(1));
            self.hold_remaining_ticks = rng.range_u32(min_h, max_h);
            if next != self.current {
                self.begin_transition(next, profile.default_transition_ticks, events);
            }
        }
    }
}

/// Spatial boundary volume for a world region.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RegionShape {
    Sphere {
        #[serde(with = "vec3_serde")]
        center: Vec3,
        radius: f32,
    },
    Aabb {
        #[serde(with = "vec3_serde")]
        min: Vec3,
        #[serde(with = "vec3_serde")]
        max: Vec3,
    },
}

impl RegionShape {
    /// Returns `true` if `point` lies inside or on the boundary of this volume.
    #[must_use]
    pub fn contains(&self, point: Vec3) -> bool {
        if !point.is_finite() {
            return false;
        }
        match *self {
            Self::Sphere { center, radius } => {
                if !center.is_finite() || !radius.is_finite() || radius < 0.0 {
                    return false;
                }
                let r = radius;
                let r_sq = r * r;
                r_sq.is_finite() && point.distance_squared(center) <= r_sq
            }
            Self::Aabb { min, max } => {
                if !min.is_finite() || !max.is_finite() {
                    return false;
                }
                let lo = min.min(max);
                let hi = min.max(max);
                point.x >= lo.x
                    && point.x <= hi.x
                    && point.y >= lo.y
                    && point.y <= hi.y
                    && point.z >= lo.z
                    && point.z <= hi.z
            }
        }
    }
}

/// Static definition of a world region volume.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionDef {
    pub id: RegionId,
    pub priority: i32,
    pub biome: BiomeId,
    pub weather_override: Option<WeatherKind>,
    pub music_mood_tag: TagId,
    pub discover_xp: u32,
    pub shape: RegionShape,
}

/// Component tracking an entity's position, currently occupied regions, and discovery set.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RegionMembership {
    #[serde(with = "vec3_serde")]
    pub position: Vec3,
    /// Containing regions ordered by descending priority, then ascending [`RegionId`].
    pub containing: Vec<RegionId>,
    /// Highest-priority containing region, if any.
    pub active_region: Option<RegionId>,
    /// Regions discovered at least once by this entity.
    pub discovered: BTreeSet<RegionId>,
}

impl RegionMembership {
    /// Creates a new [`RegionMembership`] at `position`.
    #[must_use]
    pub fn at(position: Vec3) -> Self {
        Self {
            position,
            containing: Vec::new(),
            active_region: None,
            discovered: BTreeSet::new(),
        }
    }
}

/// Resource storing all registered [`RegionDef`]s and optional primary observer entity.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RegionRegistry {
    pub regions: BTreeMap<RegionId, RegionDef>,
    pub primary_observer: Option<StableSimId>,
}

impl RegionRegistry {
    /// Creates an empty [`RegionRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a [`RegionDef`].
    pub fn register(&mut self, def: RegionDef) {
        self.regions.insert(def.id, def);
    }

    /// Removes a region by ID.
    pub fn remove(&mut self, id: RegionId) -> Option<RegionDef> {
        self.regions.remove(&id)
    }

    /// Looks up a region definition by ID.
    #[must_use]
    pub fn get(&self, id: RegionId) -> Option<&RegionDef> {
        self.regions.get(&id)
    }

    /// Returns all regions containing `point`, ordered by descending `priority`, then ascending `RegionId`.
    #[must_use]
    pub fn regions_containing(&self, point: Vec3) -> Vec<&RegionDef> {
        let mut hits: Vec<&RegionDef> = self
            .regions
            .values()
            .filter(|def| def.shape.contains(point))
            .collect();
        hits.sort_by_key(|def| (Reverse(def.priority), def.id));
        hits
    }

    /// Updates `membership` against all registered regions, emitting enter/exit/discover events.
    pub fn update_membership(
        &self,
        entity: StableSimId,
        membership: &mut RegionMembership,
        events: &mut Vec<WorldEnvEvent>,
    ) {
        let hits = self.regions_containing(membership.position);
        let new_ids: Vec<RegionId> = hits.iter().map(|d| d.id).collect();
        let new_active = new_ids.first().copied();

        for &old_id in &membership.containing {
            if !new_ids.contains(&old_id) {
                let priority = self.regions.get(&old_id).map_or(0, |d| d.priority);
                events.push(WorldEnvEvent::RegionExited {
                    entity,
                    region: old_id,
                    priority,
                });
            }
        }

        for def in &hits {
            if !membership.containing.contains(&def.id) {
                events.push(WorldEnvEvent::RegionEntered {
                    entity,
                    region: def.id,
                    priority: def.priority,
                });
                if membership.discovered.insert(def.id) {
                    events.push(WorldEnvEvent::RegionDiscovered {
                        entity,
                        region: def.id,
                        discover_xp: def.discover_xp,
                    });
                }
            }
        }

        if membership.active_region != new_active {
            events.push(WorldEnvEvent::ActiveRegionChanged {
                entity,
                previous: membership.active_region,
                current: new_active,
            });
        }

        membership.containing = new_ids;
        membership.active_region = new_active;
    }
}

/// Deterministic command targeting calendar, weather, and regions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WorldEnvCmd {
    SetTimeScale(TimeScale),
    AdvanceGameSeconds(u64),
    ScheduleAlarm {
        tag: u32,
        schedule: AlarmSchedule,
    },
    CancelAlarm {
        alarm_id: u64,
    },
    SetWeather {
        target: WeatherKind,
        transition_ticks: u32,
    },
    SetActiveBiome(BiomeId),
    SetEntityPosition {
        entity: StableSimId,
        #[serde(with = "vec3_serde")]
        position: Vec3,
    },
    SetPrimaryObserver(Option<StableSimId>),
}

/// Structured event emitted by [`step_world_env_system`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldEnvEvent {
    DayPhaseChanged {
        from: DayPhase,
        to: DayPhase,
    },
    DayRolledOver {
        year: u32,
        month: u8,
        day: u8,
        season: Season,
    },
    SeasonChanged {
        from: Season,
        to: Season,
    },
    CalendarAlarmFired {
        alarm_id: u64,
        tag: u32,
        game_seconds: u64,
    },
    WeatherTransitionStarted {
        from: WeatherKind,
        to: WeatherKind,
        duration_ticks: u32,
    },
    WeatherChanged {
        from: WeatherKind,
        to: WeatherKind,
    },
    RegionEntered {
        entity: StableSimId,
        region: RegionId,
        priority: i32,
    },
    RegionExited {
        entity: StableSimId,
        region: RegionId,
        priority: i32,
    },
    RegionDiscovered {
        entity: StableSimId,
        region: RegionId,
        discover_xp: u32,
    },
    ActiveRegionChanged {
        entity: StableSimId,
        previous: Option<RegionId>,
        current: Option<RegionId>,
    },
}

/// Advances world calendar, scheduled alarms, region memberships, and Markov weather transitions.
#[allow(clippy::too_many_arguments)]
pub fn step_world_env_system(
    clock: Res<SimClock>,
    mut rng: ResMut<SimRng>,
    entity_index: Res<StableEntityIndex>,
    mut calendar: ResMut<WorldCalendar>,
    biomes: Res<BiomeWeatherCatalog>,
    mut weather: ResMut<WeatherState>,
    mut regions: ResMut<RegionRegistry>,
    mut cmds: ResMut<SimEventQueue<WorldEnvCmd>>,
    mut events: ResMut<SimEventQueue<WorldEnvEvent>>,
    mut membership_query: Query<(&StableSimId, &mut RegionMembership)>,
) {
    let mut emitted = Vec::new();

    let drained: Vec<WorldEnvCmd> = cmds.drain().collect();
    for cmd in drained {
        match cmd {
            WorldEnvCmd::SetTimeScale(scale) => {
                calendar.tick_scale = scale;
            }
            WorldEnvCmd::AdvanceGameSeconds(secs) => {
                calendar.advance_game_seconds(secs, &mut emitted);
            }
            WorldEnvCmd::ScheduleAlarm { tag, schedule } => {
                calendar.schedule_alarm(tag, schedule);
            }
            WorldEnvCmd::CancelAlarm { alarm_id } => {
                calendar.cancel_alarm(alarm_id);
            }
            WorldEnvCmd::SetWeather {
                target,
                transition_ticks,
            } => {
                weather.begin_transition(target, transition_ticks, &mut emitted);
            }
            WorldEnvCmd::SetActiveBiome(biome) => {
                weather.active_biome = biome;
            }
            WorldEnvCmd::SetEntityPosition { entity, position } => {
                if position.is_finite()
                    && let Some(ecs_ent) = entity_index.get(entity)
                    && let Ok((_, mut membership)) = membership_query.get_mut(ecs_ent)
                {
                    membership.position = position;
                }
            }
            WorldEnvCmd::SetPrimaryObserver(observer) => {
                regions.primary_observer = observer;
            }
        }
    }

    calendar.step_tick(clock.hz, &mut emitted);

    let mut entities: Vec<StableSimId> = membership_query.iter().map(|(&id, _)| id).collect();
    entities.sort();

    for id in entities {
        if let Some(ecs_ent) = entity_index.get(id)
            && let Ok((_, mut membership)) = membership_query.get_mut(ecs_ent)
        {
            regions.update_membership(id, &mut membership, &mut emitted);
        }
    }

    if let Some(obs_id) = regions.primary_observer
        && let Some(ecs_ent) = entity_index.get(obs_id)
        && let Ok((_, membership)) = membership_query.get(ecs_ent)
    {
        if let Some(active_reg_id) = membership.active_region
            && let Some(def) = regions.get(active_reg_id)
        {
            weather.active_biome = def.biome;
            weather.override_weather = def.weather_override;
        } else {
            weather.override_weather = None;
        }
    }

    let default_profile = BiomeWeatherProfile::temperate(weather.active_biome);
    let profile = biomes.get(weather.active_biome).unwrap_or(&default_profile);
    weather.step_tick(profile, calendar.season, &mut rng, &mut emitted);

    events.extend(emitted);
}

/// Synchronizes [`WeatherState`] into [`CausalEnvResource`] so [`foreplay_core::causal_field::WorldField`]
/// thermodynamics, evaporation, and snow/slush phase sweeps follow live weather & seasonal ambient temperature.
pub fn sync_world_env_to_causal_env_system(
    weather: Option<Res<WeatherState>>,
    causal_env: Option<ResMut<CausalEnvResource>>,
) {
    let (Some(weather), Some(mut causal_env)) = (weather, causal_env) else {
        return;
    };
    let mods = weather.modifiers;
    let wetness = clamp_finite_f32(mods.wetness_rate, 0.0, 1.0, 0.0);
    causal_env.0.ambient_temp_c = sanitize_f32(mods.ambient_temp_c, 20.0);
    causal_env.0.wind_speed_mps = finite_nonneg_f32(mods.wind_speed);
    causal_env.0.precip_rate = match weather.current {
        WeatherKind::LightRain => 0.35_f32.max(wetness),
        WeatherKind::Rainy => 0.70_f32.max(wetness),
        WeatherKind::Storm => 1.0_f32.max(wetness),
        WeatherKind::Blizzard => 0.55_f32.max(wetness),
        _ => wetness,
    };
    causal_env.0.humidity = match weather.current {
        WeatherKind::Clear | WeatherKind::SandStorm => 0.25,
        WeatherKind::PartlyCloudy => 0.40,
        WeatherKind::Cloudy | WeatherKind::Overcast => 0.58,
        WeatherKind::Foggy => 0.88,
        WeatherKind::LightRain | WeatherKind::Rainy | WeatherKind::Storm => {
            clamp_finite_f32(0.70 + 0.30 * wetness, 0.0, 1.0, 0.70)
        }
        WeatherKind::Blizzard => 0.80,
    };
}

fn hash_day_phase(h: &mut SimHasher, phase: DayPhase) {
    h.write_u8(match phase {
        DayPhase::Dawn => 0,
        DayPhase::Day => 1,
        DayPhase::Dusk => 2,
        DayPhase::Night => 3,
    });
}

fn hash_season(h: &mut SimHasher, season: Season) {
    h.write_u8(match season {
        Season::Spring => 0,
        Season::Summer => 1,
        Season::Autumn => 2,
        Season::Winter => 3,
    });
}

/// Feeds [`WorldCalendar`] deterministically into `h`.
pub fn hash_world_calendar(h: &mut SimHasher, cal: &WorldCalendar) {
    h.write_u32(cal.tick_scale.numerator);
    h.write_u32(cal.tick_scale.denominator);
    h.write_u32(cal.sim_hz);
    h.write_u32(cal.year);
    h.write_u8(cal.month);
    h.write_u8(cal.day);
    h.write_u32(cal.second_of_day);
    h.write_u64(cal.subsecond_accum);
    h.write_u64(cal.total_game_seconds);
    h.write_f32(cal.solar_elevation_rad);
    h.write_f32(cal.moon_phase);
    h.write_f32(cal.ambient_lux);
    hash_day_phase(h, cal.day_phase);
    hash_season(h, cal.season);
    h.write_u64(cal.next_alarm_id);
    h.write_u32(cal.alarms.len() as u32);
    for a in &cal.alarms {
        h.write_u64(a.id);
        h.write_u32(a.tag);
        h.write_bool(a.enabled);
        match a.schedule {
            AlarmSchedule::OneShot {
                trigger_at_game_secs,
            } => {
                h.write_u8(0);
                h.write_u64(trigger_at_game_secs);
            }
            AlarmSchedule::Recurring {
                next_trigger_game_secs,
                interval_secs,
            } => {
                h.write_u8(1);
                h.write_u64(next_trigger_game_secs);
                h.write_u64(interval_secs);
            }
            AlarmSchedule::Daily {
                target_second_of_day,
                last_fired_day_index,
            } => {
                h.write_u8(2);
                h.write_u32(target_second_of_day);
                h.write_u64(last_fired_day_index.unwrap_or(u64::MAX));
            }
        }
    }
}

/// Feeds [`WeatherState`] deterministically into `h`.
pub fn hash_weather_state(h: &mut SimHasher, w: &WeatherState) {
    h.write_u8(w.current.index() as u8);
    h.write_u8(w.target.index() as u8);
    h.write_u32(w.transition_ticks);
    h.write_u32(w.transition_elapsed_ticks);
    h.write_u32(w.hold_remaining_ticks);
    h.write_u32(w.active_biome.0);
    h.write_u8(w.override_weather.map_or(u8::MAX, |k| k.index() as u8));
    h.write_f32(w.modifiers.wetness_rate);
    h.write_f32(w.modifiers.visibility_mult);
    h.write_f32(w.modifiers.hearing_noise_floor);
    h.write_f32(w.modifiers.wind_speed);
    h.write_f32(w.modifiers.ambient_temp_c);
}

/// Feeds [`RegionMembership`] deterministically into `h`.
pub fn hash_region_membership(h: &mut SimHasher, m: &RegionMembership) {
    h.write_f32(m.position.x);
    h.write_f32(m.position.y);
    h.write_f32(m.position.z);
    h.write_u32(m.active_region.map_or(u32::MAX, |r| r.0));
    h.write_u32(m.containing.len() as u32);
    for r in &m.containing {
        h.write_u32(r.0);
    }
    h.write_u32(m.discovered.len() as u32);
    for r in &m.discovered {
        h.write_u32(r.0);
    }
}

/// Computes a canonical FNV-1a 64-bit digest over all world-environment state in `world`.
pub fn compute_world_env_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u8(0x01);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }
    if let Some(rng) = world.get_resource::<SimRng>() {
        h.write_u8(0x02);
        h.write_u64(rng.state());
    }
    if let Some(cal) = world.get_resource::<WorldCalendar>() {
        h.write_u8(0x70);
        hash_world_calendar(&mut h, cal);
    }
    if let Some(weather) = world.get_resource::<WeatherState>() {
        h.write_u8(0x71);
        hash_weather_state(&mut h, weather);
    }
    if let Some(regions) = world.get_resource::<RegionRegistry>() {
        h.write_u8(0x72);
        h.write_u64(regions.primary_observer.map_or(u64::MAX, |id| id.0));
        h.write_u32(regions.regions.len() as u32);
        for def in regions.regions.values() {
            h.write_u32(def.id.0);
            h.write_i32(def.priority);
            h.write_u32(def.biome.0);
            h.write_u8(def.weather_override.map_or(u8::MAX, |w| w.index() as u8));
            h.write_u32(def.music_mood_tag.0);
            h.write_u32(def.discover_xp);
            match def.shape {
                RegionShape::Sphere { center, radius } => {
                    h.write_u8(0);
                    h.write_f32(center.x);
                    h.write_f32(center.y);
                    h.write_f32(center.z);
                    h.write_f32(radius);
                }
                RegionShape::Aabb { min, max } => {
                    h.write_u8(1);
                    h.write_f32(min.x);
                    h.write_f32(min.y);
                    h.write_f32(min.z);
                    h.write_f32(max.x);
                    h.write_f32(max.y);
                    h.write_f32(max.z);
                }
            }
        }
    }

    let mut entities: Vec<(StableSimId, Entity)> = {
        let mut q = world.query::<(Entity, &StableSimId)>();
        q.iter(world).map(|(e, &id)| (id, e)).collect()
    };
    entities.sort_by_key(|(id, _)| *id);

    h.write_u8(0x73);
    h.write_u32(entities.len() as u32);
    for (stable_id, entity) in entities {
        h.write_u64(stable_id.0);
        if let Some(m) = world.get::<RegionMembership>(entity) {
            h.write_u8(0x74);
            hash_region_membership(&mut h, m);
        }
    }

    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::advance_clock;
    use crate::events::SimOutcome;
    use crate::ids::StableIdAllocator;
    use bevy_ecs::prelude::{IntoScheduleConfigs, Schedule};

    struct WorldEnvHarness {
        world: World,
        schedule: Schedule,
    }

    impl WorldEnvHarness {
        fn new(seed: u64, calendar: WorldCalendar) -> Self {
            let mut world = World::new();
            world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
            world.insert_resource(SimRng::new(seed));
            world.insert_resource(StableIdAllocator::default());
            world.insert_resource(StableEntityIndex::default());
            world.insert_resource(calendar);
            world.insert_resource(BiomeWeatherCatalog::default());
            world.insert_resource(WeatherState::default());
            world.insert_resource(RegionRegistry::default());
            world.insert_resource(SimEventQueue::<WorldEnvCmd>::new());
            world.insert_resource(SimEventQueue::<WorldEnvEvent>::new());
            world.insert_resource(SimEventQueue::<SimOutcome>::new());

            let mut schedule = Schedule::default();
            schedule.add_systems((advance_clock, step_world_env_system).chain());
            Self { world, schedule }
        }

        fn spawn_observer(&mut self, position: Vec3) -> StableSimId {
            let id = self.world.resource_mut::<StableIdAllocator>().alloc();
            let entity = self.world.spawn((id, RegionMembership::at(position))).id();
            self.world
                .resource_mut::<StableEntityIndex>()
                .register(id, entity);
            id
        }

        fn push(&mut self, cmd: WorldEnvCmd) {
            self.world
                .resource_mut::<SimEventQueue<WorldEnvCmd>>()
                .push(cmd);
        }

        fn step(&mut self) {
            self.schedule.run(&mut self.world);
        }

        fn step_n(&mut self, n: u32) {
            for _ in 0..n {
                self.schedule.run(&mut self.world);
            }
        }

        fn drain_events(&mut self) -> Vec<WorldEnvEvent> {
            self.world
                .resource_mut::<SimEventQueue<WorldEnvEvent>>()
                .drain()
                .collect()
        }
    }

    #[test]
    fn calendar_wrap_day_phases_and_alarms() {
        let mut cal = WorldCalendar::new(23 * 3600, TimeScale::new(3600, 1));
        cal.day = 30;
        cal.month = 3;
        cal.recompute_astronomy();

        let one_shot_at = cal.total_game_seconds + 1800;
        let recurring_start = cal.total_game_seconds + 1200;

        let mut h = WorldEnvHarness::new(11, cal);
        h.push(WorldEnvCmd::ScheduleAlarm {
            tag: 100,
            schedule: AlarmSchedule::OneShot {
                trigger_at_game_secs: one_shot_at,
            },
        });
        h.push(WorldEnvCmd::ScheduleAlarm {
            tag: 200,
            schedule: AlarmSchedule::Recurring {
                next_trigger_game_secs: recurring_start,
                interval_secs: 1800,
            },
        });
        h.push(WorldEnvCmd::ScheduleAlarm {
            tag: 300,
            schedule: AlarmSchedule::Daily {
                target_second_of_day: 6 * 3600,
                last_fired_day_index: None,
            },
        });

        h.step_n(1440);
        let evs = h.drain_events();

        let cal_after = h.world.resource::<WorldCalendar>();
        assert_eq!(cal_after.month, 4);
        assert_eq!(cal_after.day, 1);
        assert_eq!(cal_after.season, Season::Summer);
        assert_eq!(cal_after.day_phase, DayPhase::Day);
        assert!(cal_after.ambient_lux > 50_000.0);

        assert!(evs.iter().any(|e| matches!(
            e,
            WorldEnvEvent::DayRolledOver {
                year: 1,
                month: 4,
                day: 1,
                season: Season::Summer,
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            WorldEnvEvent::SeasonChanged {
                from: Season::Spring,
                to: Season::Summer,
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            WorldEnvEvent::DayPhaseChanged {
                to: DayPhase::Dawn,
                ..
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            WorldEnvEvent::DayPhaseChanged {
                to: DayPhase::Day,
                ..
            }
        )));

        let one_shot_count = evs
            .iter()
            .filter(|e| matches!(e, WorldEnvEvent::CalendarAlarmFired { tag: 100, .. }))
            .count();
        let recurring_count = evs
            .iter()
            .filter(|e| matches!(e, WorldEnvEvent::CalendarAlarmFired { tag: 200, .. }))
            .count();
        let daily_count = evs
            .iter()
            .filter(|e| matches!(e, WorldEnvEvent::CalendarAlarmFired { tag: 300, .. }))
            .count();
        assert_eq!(one_shot_count, 1);
        assert!(recurring_count >= 20);
        assert_eq!(daily_count, 1);
    }

    #[test]
    fn weather_markov_transitions_and_interpolated_modifiers() {
        let mut h = WorldEnvHarness::new(42, WorldCalendar::default());
        {
            let mut biomes = h.world.resource_mut::<BiomeWeatherCatalog>();
            let mut profile = BiomeWeatherProfile::temperate(BiomeId(0));
            profile.min_hold_ticks = 5;
            profile.max_hold_ticks = 10;
            profile.default_transition_ticks = 20;
            biomes.register(profile);
        }
        {
            let mut ws = h.world.resource_mut::<WeatherState>();
            ws.hold_remaining_ticks = 2;
        }

        h.push(WorldEnvCmd::SetWeather {
            target: WeatherKind::Storm,
            transition_ticks: 20,
        });
        h.step_n(10);

        let mid_mods = h.world.resource::<WeatherState>().modifiers;
        let clear_mods = WeatherKind::Clear.baseline_modifiers(18.0);
        let storm_mods = WeatherKind::Storm.baseline_modifiers(18.0);
        assert!(mid_mods.wetness_rate > clear_mods.wetness_rate);
        assert!(mid_mods.wetness_rate < storm_mods.wetness_rate);
        assert!(mid_mods.visibility_mult < clear_mods.visibility_mult);
        assert!(mid_mods.visibility_mult > storm_mods.visibility_mult);
        assert!(mid_mods.hearing_noise_floor > clear_mods.hearing_noise_floor);

        h.step_n(10);
        let ws = h.world.resource::<WeatherState>();
        assert_eq!(ws.current, WeatherKind::Storm);
        assert!((ws.modifiers.wetness_rate - 1.0).abs() < 1e-5);

        h.step_n(300);
        let evs = h.drain_events();
        assert!(
            evs.iter()
                .any(|e| matches!(e, WorldEnvEvent::WeatherTransitionStarted { .. }))
        );
        assert!(
            evs.iter()
                .any(|e| matches!(e, WorldEnvEvent::WeatherChanged { .. }))
        );
    }

    #[test]
    fn nested_priority_regions_enter_exit_discover_and_weather_override() {
        let mut h = WorldEnvHarness::new(777, WorldCalendar::default());
        {
            let mut biomes = h.world.resource_mut::<BiomeWeatherCatalog>();
            biomes.register(BiomeWeatherProfile::arctic(BiomeId(2)));
        }
        {
            let mut reg = h.world.resource_mut::<RegionRegistry>();
            reg.register(RegionDef {
                id: RegionId(1),
                priority: 1,
                biome: BiomeId(0),
                weather_override: None,
                music_mood_tag: TagId(10),
                discover_xp: 50,
                shape: RegionShape::Sphere {
                    center: Vec3::ZERO,
                    radius: 100.0,
                },
            });
            reg.register(RegionDef {
                id: RegionId(2),
                priority: 10,
                biome: BiomeId(2),
                weather_override: Some(WeatherKind::Blizzard),
                music_mood_tag: TagId(20),
                discover_xp: 250,
                shape: RegionShape::Aabb {
                    min: Vec3::new(-10.0, -10.0, -10.0),
                    max: Vec3::new(10.0, 10.0, 10.0),
                },
            });
        }

        let player = h.spawn_observer(Vec3::new(200.0, 0.0, 0.0));
        h.push(WorldEnvCmd::SetPrimaryObserver(Some(player)));
        h.step();
        assert!(h.drain_events().is_empty());

        h.push(WorldEnvCmd::SetEntityPosition {
            entity: player,
            position: Vec3::new(50.0, 0.0, 0.0),
        });
        h.step();
        let evs = h.drain_events();
        assert!(evs.contains(&WorldEnvEvent::RegionEntered {
            entity: player,
            region: RegionId(1),
            priority: 1,
        }));
        assert!(evs.contains(&WorldEnvEvent::RegionDiscovered {
            entity: player,
            region: RegionId(1),
            discover_xp: 50,
        }));
        assert!(evs.contains(&WorldEnvEvent::ActiveRegionChanged {
            entity: player,
            previous: None,
            current: Some(RegionId(1)),
        }));

        h.push(WorldEnvCmd::SetEntityPosition {
            entity: player,
            position: Vec3::new(0.0, 0.0, 0.0),
        });
        h.step();
        let evs = h.drain_events();
        assert!(evs.contains(&WorldEnvEvent::RegionEntered {
            entity: player,
            region: RegionId(2),
            priority: 10,
        }));
        assert!(evs.contains(&WorldEnvEvent::RegionDiscovered {
            entity: player,
            region: RegionId(2),
            discover_xp: 250,
        }));
        assert!(evs.contains(&WorldEnvEvent::ActiveRegionChanged {
            entity: player,
            previous: Some(RegionId(1)),
            current: Some(RegionId(2)),
        }));
        assert_eq!(
            h.world.resource::<WeatherState>().override_weather,
            Some(WeatherKind::Blizzard)
        );

        h.push(WorldEnvCmd::SetEntityPosition {
            entity: player,
            position: Vec3::new(50.0, 0.0, 0.0),
        });
        h.step();
        let exit_evs = h.drain_events();
        assert!(exit_evs.contains(&WorldEnvEvent::RegionExited {
            entity: player,
            region: RegionId(2),
            priority: 10,
        }));
        assert!(exit_evs.contains(&WorldEnvEvent::ActiveRegionChanged {
            entity: player,
            previous: Some(RegionId(2)),
            current: Some(RegionId(1)),
        }));

        h.push(WorldEnvCmd::SetEntityPosition {
            entity: player,
            position: Vec3::new(2.0, 0.0, 0.0),
        });
        h.step();
        let reenter_evs = h.drain_events();
        assert!(reenter_evs.contains(&WorldEnvEvent::RegionEntered {
            entity: player,
            region: RegionId(2),
            priority: 10,
        }));
        assert!(
            !reenter_evs
                .iter()
                .any(|e| matches!(e, WorldEnvEvent::RegionDiscovered { .. }))
        );
    }

    #[test]
    fn serde_round_trip_and_bit_exact_determinism() {
        fn run_once() -> (u64, String, Vec<WorldEnvEvent>) {
            let mut h = WorldEnvHarness::new(
                0xCAFE_BABE_1234_5678,
                WorldCalendar::new(5 * 3600 + 3500, TimeScale::new(60, 1)),
            );
            {
                let mut reg = h.world.resource_mut::<RegionRegistry>();
                reg.register(RegionDef {
                    id: RegionId(1),
                    priority: 5,
                    biome: BiomeId(0),
                    weather_override: None,
                    music_mood_tag: TagId(3),
                    discover_xp: 100,
                    shape: RegionShape::Sphere {
                        center: Vec3::ZERO,
                        radius: 50.0,
                    },
                });
            }
            let obs = h.spawn_observer(Vec3::new(10.0, 0.0, 0.0));
            h.push(WorldEnvCmd::SetPrimaryObserver(Some(obs)));
            h.push(WorldEnvCmd::ScheduleAlarm {
                tag: 9,
                schedule: AlarmSchedule::Recurring {
                    next_trigger_game_secs: 5 * 3600 + 4000,
                    interval_secs: 600,
                },
            });
            h.push(WorldEnvCmd::SetWeather {
                target: WeatherKind::Rainy,
                transition_ticks: 30,
            });
            h.step_n(90);

            let digest = compute_world_env_digest(&mut h.world);
            let cal = h.world.resource::<WorldCalendar>();
            let cal_json = serde_json::to_string(cal).unwrap();
            let cal_back: WorldCalendar = serde_json::from_str(&cal_json).unwrap();
            assert_eq!(&cal_back, cal);

            let ws = h.world.resource::<WeatherState>();
            let ws_json = serde_json::to_string(ws).unwrap();
            let ws_back: WeatherState = serde_json::from_str(&ws_json).unwrap();
            assert_eq!(&ws_back, ws);

            let reg = h.world.resource::<RegionRegistry>();
            let reg_json = serde_json::to_string(reg).unwrap();
            let reg_back: RegionRegistry = serde_json::from_str(&reg_json).unwrap();
            assert_eq!(&reg_back, reg);

            (digest, cal_json, h.drain_events())
        }

        let (d1, j1, e1) = run_once();
        let (d2, j2, e2) = run_once();
        assert_eq!(d1, d2);
        assert_eq!(j1, j2);
        assert_eq!(e1, e2);
    }

    #[test]
    fn weather_sync_drives_causal_env_and_world_field_moisture() {
        use crate::causal_ecs::CausalEnvResource;
        use crate::{SimConfig, SimWorld};
        use foreplay_core::causal_field::{
            ActiveTier, FieldCellCoord, ResponseCardId, WorldFieldCell32,
        };

        let mut sim = SimWorld::with_advanced_systems(SimConfig::default());
        let coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        {
            let mut dry = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 20.0);
            dry.set_active_tier(ActiveTier::Hz30);
            sim.world_field_mut().set_cell(coord, dry);
        }
        let initial_moisture = sim.world_field().get_cell(coord).unwrap().moisture();

        sim.world_mut()
            .resource_mut::<SimEventQueue<WorldEnvCmd>>()
            .push(WorldEnvCmd::SetWeather {
                target: WeatherKind::Storm,
                transition_ticks: 0,
            });
        sim.step_n(120);

        let env = sim.world().resource::<CausalEnvResource>().0;
        assert!(
            env.precip_rate >= 0.9,
            "Storm must drive CausalEnv precip_rate"
        );
        assert!(env.humidity >= 0.9);
        let after_moisture = sim.world_field().get_cell(coord).unwrap().moisture();
        assert!(
            after_moisture > initial_moisture,
            "Storm precipitation should moisten active WorldField cell: {initial_moisture} -> {after_moisture}"
        );
    }
}
