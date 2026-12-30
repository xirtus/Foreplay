// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-unfold bridge uniting [`crate::living::city::City`] with
//! [`TimeCrystalTimeline`] and 32-byte [`DualCultureField`] snapshots.
//!
//! Reads only `city.quarters[i].report` and `city.quarters[i].now` through a
//! shared `&City` reference — never unfolding `ELZ1`-compressed quarters,
//! never mutating `living::*`, and adding zero bytes to `living::Person`.

use crate::living::city::{City, Report};
use crate::living::life::DAY;

use super::culture_field::{DUAL_CULTURE_LANES, DualCultureField};
use super::time_crystal::{EventSchedule, TimeCrystalCity, TimeCrystalQuarter};
use super::timeline::{CounterfactualDiff, CounterfactualShock, TimeCrystalTimeline};

const DAYS_PER_WEEK: i64 = 7;
/// Reference occupancy used to aggregate per-room daily rent across a quarter.
const RESIDENTS_PER_ROOM: i64 = 4;
/// Target wage-to-rent ratio at full employment (120%, matching
/// `TimeCrystalCity::metropolis`'s 120:95 ~= 1.26 scale on the same cents/day
/// basis as `living::city`'s `14_000` cents/week rent norm instead of mixing
/// weekly rent with hardcoded `$1.40/day` wages).
const WAGE_TO_RENT_PCT_FULL_EMP: i128 = 120;
const BASE_HOUSEHOLDS_CENTS_PER_CAPITA: i64 = 5_000;
const BASE_MERCHANTS_CENTS_PER_CAPITA: i64 = 25_000;
/// Minimum reserve coverage so baseline flows and 365-day policy shocks do not
/// prematurely clamp household or merchant balances to zero.
const HOUSEHOLD_RENT_RESERVE_DAYS: i64 = 60;
const MERCHANT_PAYROLL_RESERVE_DAYS: i64 = 180;

#[inline]
const fn quarter_town_id(index: usize) -> u16 {
    (index % (usize::from(u16::MAX) + 1)) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QuarterEconomics {
    daily_rent_cents: i64,
    daily_wages_cents: i64,
    households_cents: i64,
    merchants_cents: i64,
}

fn quarter_economics(report: &Report) -> QuarterEconomics {
    let pop = report.people;
    if pop == 0 {
        return QuarterEconomics {
            daily_rent_cents: 0,
            daily_wages_cents: 0,
            households_cents: 0,
            merchants_cents: 0,
        };
    }
    let daily_rent_per_room = report.rent.max(0) / DAYS_PER_WEEK;
    let occupied_rooms = i64::from(pop) / RESIDENTS_PER_ROOM + 1;
    let daily_rent_cents = daily_rent_per_room.saturating_mul(occupied_rooms);
    let employed = pop.saturating_sub(report.idle);
    let daily_wages_cents = if employed == 0 || daily_rent_cents == 0 {
        0
    } else {
        (i128::from(daily_rent_cents)
            .saturating_mul(i128::from(employed))
            .saturating_mul(WAGE_TO_RENT_PCT_FULL_EMP)
            / (i128::from(pop) * 100))
            .clamp(0, i128::from(i64::MAX)) as i64
    };
    let households_cents = i64::from(pop)
        .saturating_mul(BASE_HOUSEHOLDS_CENTS_PER_CAPITA)
        .max(daily_rent_cents.saturating_mul(HOUSEHOLD_RENT_RESERVE_DAYS));
    let merchants_cents = i64::from(pop)
        .saturating_mul(BASE_MERCHANTS_CENTS_PER_CAPITA)
        .max(daily_wages_cents.saturating_mul(MERCHANT_PAYROLL_RESERVE_DAYS));
    QuarterEconomics {
        daily_rent_cents,
        daily_wages_cents,
        households_cents,
        merchants_cents,
    }
}

#[inline]
fn norm_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        norm_zero_f32(v.clamp(0.0, 1.0))
    } else {
        0.0
    }
}

#[inline]
fn sanitize_worth(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.1)
    } else {
        1.0
    }
}

#[inline]
fn normalize_non_positive(v: f32) -> f32 {
    if !v.is_finite() || v >= 0.0 {
        0.0
    } else {
        v.max(-1.0)
    }
}

fn synthesize_dual_culture(report: &Report, rough: f32) -> DualCultureField {
    let rough = sanitize_unit(rough);
    let pop = report.people;
    let unemp = if pop > 0 {
        norm_zero_f32((report.idle as f32 / pop as f32).clamp(0.0, 1.0))
    } else {
        0.0
    };
    let worth_non_neg = if report.worth.is_finite() {
        norm_zero_f32(report.worth.max(0.0))
    } else {
        0.0
    };
    let prosperity = norm_zero_f32(
        ((worth_non_neg / 2.0).clamp(0.0, 1.0) * (1.0 - unemp)).clamp(0.0, 1.0),
    );
    let backlash = norm_zero_f32((rough * 0.55 + unemp * 0.45).clamp(0.0, 1.0));
    let neg_backlash = if backlash == 0.0 { 0.0 } else { -backlash };
    DualCultureField {
        channels: [
            norm_zero_f32(rough * 0.65),
            norm_zero_f32(prosperity * 0.55),
            norm_zero_f32((0.3 + 0.4 * rough).min(1.0) * 0.4),
            norm_zero_f32(prosperity * 0.50),
            neg_backlash,
            norm_zero_f32((rough + unemp).min(1.0)),
            0.85,
            norm_zero_f32((rough * 0.7).clamp(0.0, 1.0)),
        ],
    }
}

/// Sanitized zero-unfold macro snapshot of one [`crate::living::city::Quarter`],
/// carrying an exact 32-byte [`DualCultureField`] for `~3 ns` NPC trait queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuarterSocietySnapshot {
    pub quarter_index: u32,
    pub population: u32,
    pub unemployed: u32,
    pub open_posts: u32,
    pub rough: f32,
    pub worth: f32,
    pub daily_rent_cents: i64,
    pub dual_culture: DualCultureField,
}

/// Zero-unfold bridge pairing per-quarter [`QuarterSocietySnapshot`]s with a
/// zero-sum [`TimeCrystalTimeline`] for non-mutating counterfactual forecasts.
#[derive(Clone, Debug)]
pub struct CitySocietyBridge {
    snapshots: Vec<QuarterSocietySnapshot>,
    timeline: TimeCrystalTimeline,
}

impl CitySocietyBridge {
    /// Builds a society bridge directly from `city.quarters[i].report` and
    /// `city.quarters[i].now` without unfolding any `ELZ1` quarters.
    #[must_use]
    pub fn from_city(city: &City) -> Self {
        let count = city.quarters.len();
        let mut snapshots = Vec::with_capacity(count);
        let mut tc_quarters = Vec::with_capacity(count);

        for (i, q) in city.quarters.iter().enumerate() {
            let day = q.now / DAY;
            let pop = q.report.people;
            let econ = quarter_economics(&q.report);
            let daily_food_produced = if pop == 0 {
                0
            } else {
                (pop / 5).saturating_add(16)
            };
            let food_stock = pop.saturating_mul(2);

            let mut q_tc = TimeCrystalQuarter::new(
                quarter_town_id(i),
                pop,
                food_stock,
                daily_food_produced,
                econ.daily_wages_cents,
                econ.daily_rent_cents,
                econ.households_cents,
                econ.merchants_cents,
            );
            q_tc.day = day;
            tc_quarters.push(q_tc);

            let rough = sanitize_unit(q.report.rough);
            let worth = sanitize_worth(q.report.worth);
            let dual_culture = synthesize_dual_culture(&q.report, rough);
            snapshots.push(QuarterSocietySnapshot {
                quarter_index: u32::try_from(i).unwrap_or(u32::MAX),
                population: pop,
                unemployed: q.report.idle,
                open_posts: q.report.posts,
                rough,
                worth,
                daily_rent_cents: econ.daily_rent_cents,
                dual_culture,
            });
        }

        let timeline = TimeCrystalTimeline::new(TimeCrystalCity {
            quarters: tc_quarters,
        });
        Self {
            snapshots,
            timeline,
        }
    }

    /// Number of quarters mirrored by this bridge.
    #[must_use]
    pub fn quarter_count(&self) -> usize {
        self.snapshots.len()
    }

    /// Slice of all per-quarter snapshots in city quarter order.
    #[must_use]
    pub fn snapshots(&self) -> &[QuarterSocietySnapshot] {
        &self.snapshots
    }

    /// Returns the snapshot for `quarter`, or `None` if out of bounds.
    #[must_use]
    pub fn snapshot(&self, quarter: usize) -> Option<&QuarterSocietySnapshot> {
        self.snapshots.get(quarter)
    }

    /// Shared reference to the underlying [`TimeCrystalTimeline`].
    #[must_use]
    pub fn timeline(&self) -> &TimeCrystalTimeline {
        &self.timeline
    }

    /// Mutable reference to the underlying [`TimeCrystalTimeline`].
    pub fn timeline_mut(&mut self) -> &mut TimeCrystalTimeline {
        &mut self.timeline
    }

    /// Total population across all quarters in the timeline.
    #[must_use]
    pub fn total_population(&self) -> u64 {
        self.timeline.city().total_population()
    }

    /// Runs a non-mutating counterfactual policy forecast over `days` with
    /// `schedule` and `shocks`, returning the exact zero-sum [`CounterfactualDiff`].
    #[must_use]
    pub fn forecast_policy(
        &self,
        days: u32,
        schedule: &EventSchedule,
        shocks: &[CounterfactualShock],
    ) -> CounterfactualDiff {
        self.timeline
            .simulate_counterfactual(days, schedule, shocks)
            .2
    }

    /// Population-weighted average [`DualCultureField`] across all quarters
    /// (`f64`-accumulated; returns all-zero field on an empty or zero-population city).
    #[must_use]
    pub fn mean_ambient_mood(&self) -> DualCultureField {
        if self.snapshots.is_empty() {
            return DualCultureField::default();
        }
        let mut acc = [0.0_f64; DUAL_CULTURE_LANES];
        let mut total_weight = 0.0_f64;
        for snap in &self.snapshots {
            let weight = f64::from(snap.population);
            if weight == 0.0 {
                continue;
            }
            total_weight += weight;
            for (dst, &ch) in acc.iter_mut().zip(&snap.dual_culture.channels) {
                if ch.is_finite() {
                    *dst += f64::from(ch) * weight;
                }
            }
        }
        if total_weight <= 0.0 {
            return DualCultureField::default();
        }
        let mut channels = [0.0_f32; DUAL_CULTURE_LANES];
        for (dst, &sum) in channels.iter_mut().zip(&acc) {
            let avg = (sum / total_weight) as f32;
            *dst = if avg.is_finite() {
                norm_zero_f32(avg)
            } else {
                0.0
            };
        }
        channels[4] = normalize_non_positive(channels[4]);
        DualCultureField { channels }
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;

    #[test]
    fn quarter_town_id_preserves_full_u16_range() {
        assert_eq!(quarter_town_id(0), 0);
        assert_eq!(quarter_town_id(usize::from(u16::MAX) - 1), u16::MAX - 1);
        assert_eq!(quarter_town_id(usize::from(u16::MAX)), u16::MAX);
        assert_eq!(quarter_town_id(usize::from(u16::MAX) + 1), 0);
        assert_eq!(quarter_town_id(usize::from(u16::MAX) * 2 + 1), u16::MAX);
    }

    #[test]
    fn wage_and_rent_share_unit_scale_and_stay_bounded() {
        let low_unemp = quarter_economics(&Report {
            worth: 1.0,
            rough: 0.1,
            rent: 14_000,
            rooms: 4,
            posts: 4,
            idle: 2,
            people: 20,
        });
        assert_eq!(low_unemp.daily_rent_cents, 12_000);
        assert_eq!(low_unemp.daily_wages_cents, 12_960);
        assert!(low_unemp.daily_wages_cents >= low_unemp.daily_rent_cents);
        assert!(low_unemp.daily_wages_cents <= low_unemp.daily_rent_cents * 2);

        let all_idle = quarter_economics(&Report {
            worth: 1.0,
            rough: 0.5,
            rent: 14_000,
            rooms: 4,
            posts: 0,
            idle: 20,
            people: 20,
        });
        assert_eq!(all_idle.daily_wages_cents, 0);

        let max_rent = quarter_economics(&Report {
            worth: 1.0,
            rough: 0.0,
            rent: i64::MAX,
            rooms: 4,
            posts: 4,
            idle: 0,
            people: 20,
        });
        assert!(max_rent.daily_rent_cents >= 0);
        assert!(max_rent.daily_wages_cents >= 0);
        assert!(max_rent.households_cents >= 0);
        assert!(max_rent.merchants_cents >= 0);

        let empty = quarter_economics(&Report {
            worth: 1.0,
            rough: 0.0,
            rent: 14_000,
            rooms: 4,
            posts: 0,
            idle: 0,
            people: 0,
        });
        assert_eq!(empty.daily_rent_cents, 0);
        assert_eq!(empty.daily_wages_cents, 0);
        assert_eq!(empty.households_cents, 0);
        assert_eq!(empty.merchants_cents, 0);
    }

    #[test]
    fn real_city_bridge_keeps_wage_rent_sanity_and_zero_unfold_conservation() {
        let city = City::new(42, 4, 8);
        let bytes_before = city.bytes();
        let people_before = city.people();
        let now_before = city.now;

        let bridge = CitySocietyBridge::from_city(&city);
        assert_eq!(city.bytes(), bytes_before);
        assert_eq!(city.people(), people_before);
        assert_eq!(city.now, now_before);
        assert_eq!(bridge.timeline().city().total_delta_cents(), 0);

        for (i, q_tc) in bridge.timeline().city().quarters.iter().enumerate() {
            let report = &city.quarters[i].report;
            let snap = bridge.snapshot(i).expect("snapshot exists");
            assert_eq!(q_tc.town, quarter_town_id(i));
            assert_eq!(q_tc.daily_rent_cents, snap.daily_rent_cents);
            assert_eq!(q_tc.delta_cents(), 0);
            if report.people > 0 && report.rent > 0 {
                assert!(q_tc.daily_rent_cents > 0);
                assert!(
                    i128::from(q_tc.daily_wages_cents) * 100
                        <= i128::from(q_tc.daily_rent_cents) * WAGE_TO_RENT_PCT_FULL_EMP
                );
                let employed = report.people.saturating_sub(report.idle);
                if employed > 0 {
                    assert!(q_tc.daily_wages_cents > 0);
                }
                if u64::from(report.idle) * 10 <= u64::from(report.people) {
                    assert!(q_tc.daily_wages_cents >= q_tc.daily_rent_cents);
                }
            }
        }

        let diff = bridge.forecast_policy(
            365,
            &EventSchedule::default(),
            &[CounterfactualShock::WageDelta {
                quarter_mod: 0,
                delta_cents: 5_000,
            }],
        );
        assert!(diff.is_cash_conserved());
        assert!(diff.delta_households_cents > 0);
        assert_eq!(diff.delta_merchants_cents, -diff.delta_households_cents);
    }
}
