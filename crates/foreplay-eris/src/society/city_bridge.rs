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
            let daily_rent = if pop == 0 {
                0
            } else {
                (q.report.rent.max(0) / 7).saturating_mul(i64::from(pop) / 4 + 1)
            };
            let employed = pop.saturating_sub(q.report.idle);
            let daily_wages = i64::from(employed)
                .saturating_mul(140)
                .saturating_add(daily_rent / 4);
            let daily_food_produced = if pop == 0 {
                0
            } else {
                (pop / 5).saturating_add(16)
            };
            let food_stock = pop.saturating_mul(2);
            let households_cents = i64::from(pop).saturating_mul(5_000);
            let merchants_cents = i64::from(pop).saturating_mul(25_000);

            let mut q_tc = TimeCrystalQuarter::new(
                (i % usize::from(u16::MAX)) as u16,
                pop,
                food_stock,
                daily_food_produced,
                daily_wages,
                daily_rent,
                households_cents,
                merchants_cents,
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
                daily_rent_cents: daily_rent,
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
