// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end convergence tests for [`CitySocietyBridge`]: zero-unfold
//! ingestion from `living::city::City`, 365-day zero-sum counterfactual policy
//! forecasts, and hostile/empty report sanitization.

use foreplay_eris::living::city::{City, Report};
use foreplay_eris::living::life::DAY;
use foreplay_eris::society::{
    CitySocietyBridge, CounterfactualShock, DualCultureField, EventSchedule, PersonaTraits,
    QuarterSocietySnapshot, RareEvent, RareEventKind,
};

fn assert_valid_dual_culture(field: &DualCultureField, quarter_town: u16) {
    for (idx, &ch) in field.channels.iter().enumerate() {
        assert!(ch.is_finite(), "channel[{idx}] must be finite, got {ch}");
    }
    assert!(
        field.channels[4] <= 0.0,
        "neg_backlash channel[4] must be <= 0.0, got {}",
        field.channels[4]
    );
    for resident_id in 0..16u32 {
        let traits = PersonaTraits::from_resident(resident_id, quarter_town);
        let score = field.eval_traits(traits);
        assert!(
            score.is_finite() && (-1.0..=1.0).contains(&score),
            "eval_traits score out of [-1.0, 1.0]: {score}"
        );
    }
}

fn assert_valid_snapshot(snap: &QuarterSocietySnapshot) {
    assert!(
        snap.rough.is_finite() && (0.0..=1.0).contains(&snap.rough),
        "rough must be finite in [0.0, 1.0], got {}",
        snap.rough
    );
    assert!(
        snap.worth.is_finite() && snap.worth >= 0.1,
        "worth must be finite and >= 0.1, got {}",
        snap.worth
    );
    assert!(
        snap.daily_rent_cents >= 0,
        "daily_rent_cents must be non-negative, got {}",
        snap.daily_rent_cents
    );
    let town = (snap.quarter_index % u32::from(u16::MAX)) as u16;
    assert_valid_dual_culture(&snap.dual_culture, town);
}

#[test]
fn zero_unfold_bridge_from_real_living_city() {
    let city = City::new(42, 4, 8);
    let bytes_before = city.bytes();
    let people_before = city.people();
    let now_before = city.now;
    if !city.is_resident() {
        assert!(
            bytes_before > 0,
            "newly founded non-resident city should keep quarters folded in ELZ1"
        );
    }

    let bridge = CitySocietyBridge::from_city(&city);

    // Zero-unfold guarantee: City was passed by &City and remains identically folded.
    assert_eq!(city.bytes(), bytes_before);
    assert_eq!(city.people(), people_before);
    assert_eq!(city.now, now_before);

    assert_eq!(bridge.quarter_count(), city.quarters.len());
    assert_eq!(bridge.quarter_count(), 4);
    assert_eq!(bridge.snapshots().len(), 4);
    assert!(bridge.snapshot(4).is_none());
    assert_eq!(bridge.total_population(), city.people() as u64);
    assert!(bridge.total_population() > 0);
    assert_eq!(bridge.timeline().city().total_delta_cents(), 0);

    for (i, snap) in bridge.snapshots().iter().enumerate() {
        assert_eq!(bridge.snapshot(i), Some(snap));
        assert_eq!(snap.quarter_index, i as u32);
        assert_eq!(snap.population, city.quarters[i].report.people);
        assert_eq!(snap.unemployed, city.quarters[i].report.idle);
        assert_eq!(snap.open_posts, city.quarters[i].report.posts);
        assert_eq!(
            bridge.timeline().city().quarters[i].day,
            city.quarters[i].now / DAY
        );
        assert_eq!(bridge.timeline().city().quarters[i].delta_cents(), 0);
        assert_valid_snapshot(snap);
    }

    let ambient = bridge.mean_ambient_mood();
    assert_valid_dual_culture(&ambient, 0);
}

#[test]
fn policy_forecast_365d_conserves_cash_and_diverges() {
    let city = City::new(42, 4, 8);
    let bridge = CitySocietyBridge::from_city(&city);
    let checksum_before = bridge.timeline().checksum();

    let sched = EventSchedule::from_events(&[
        RareEvent {
            day: 30,
            kind: RareEventKind::MajorCrash,
        },
        RareEvent {
            day: 120,
            kind: RareEventKind::Birth,
        },
        RareEvent {
            day: 240,
            kind: RareEventKind::Shortage { units: 5 },
        },
    ]);
    let shocks = [
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 5_000,
        },
        CounterfactualShock::FoodProductionDelta {
            quarter_mod: 2,
            delta_units: -40,
        },
    ];

    let diff = bridge.forecast_policy(365, &sched, &shocks);
    assert!(
        diff.is_cash_conserved(),
        "cash drift detected: baseline={} fork={}",
        diff.baseline_cash_drift,
        diff.fork_cash_drift
    );
    assert_eq!(diff.baseline_day, 365);
    assert_eq!(diff.fork_day, 365);
    assert!(
        diff.delta_households_cents > 0,
        "wage subsidy should raise household balances, got {}",
        diff.delta_households_cents
    );
    assert_eq!(
        diff.delta_merchants_cents, -diff.delta_households_cents,
        "zero-sum conservation requires merchants delta == -households delta"
    );
    assert!(
        diff.delta_shortages > 0,
        "food production cut on even quarters should raise shortages, got {}",
        diff.delta_shortages
    );

    // Forecasting must not mutate the live timeline.
    assert_eq!(bridge.timeline().checksum(), checksum_before);
    assert_eq!(bridge.timeline().city().total_delta_cents(), 0);

    // Live mutable timeline stepping also preserves exact cash conservation.
    let mut stepped = bridge.clone();
    stepped.timeline_mut().step_days(30, &sched);
    assert_eq!(stepped.timeline().city().total_delta_cents(), 0);
}

#[test]
fn empty_city_and_nan_report_never_panic() {
    // 1. Zero-quarter city produces zero mood, zero population, and zero cash drift.
    let empty = City::new(42, 0, 8);
    assert!(empty.quarters.is_empty());
    let empty_bridge = CitySocietyBridge::from_city(&empty);
    assert_eq!(empty_bridge.quarter_count(), 0);
    assert!(empty_bridge.snapshots().is_empty());
    assert!(empty_bridge.snapshot(0).is_none());
    assert_eq!(empty_bridge.total_population(), 0);
    assert_eq!(empty_bridge.timeline().city().total_delta_cents(), 0);
    assert_eq!(empty_bridge.mean_ambient_mood(), DualCultureField::default());
    assert_eq!(
        empty_bridge
            .mean_ambient_mood()
            .eval_traits(PersonaTraits::from_resident(1, 0)),
        0.0
    );
    let empty_diff = empty_bridge.forecast_policy(
        365,
        &EventSchedule::default(),
        &[CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 5_000,
        }],
    );
    assert!(empty_diff.is_cash_conserved());
    assert_eq!(empty_diff.delta_households_cents, 0);
    assert_eq!(empty_diff.delta_merchants_cents, 0);
    assert_eq!(empty_diff.delta_shortages, 0);

    // 2. Hostile non-finite / out-of-range Reports never panic or leak NaN/Inf.
    let mut hostile = City::new(99, 4, 8);
    hostile.quarters[0].now = 5 * DAY + 123;
    hostile.quarters[0].report = Report {
        worth: f32::NAN,
        rough: f32::NAN,
        rent: -99_999,
        rooms: 0,
        posts: 4,
        idle: 500,
        people: 10,
    };
    hostile.quarters[1].report = Report {
        worth: f32::INFINITY,
        rough: f32::INFINITY,
        rent: i64::MAX,
        rooms: 0,
        posts: 0,
        idle: 9,
        people: 0,
    };
    hostile.quarters[2].report = Report {
        worth: f32::NEG_INFINITY,
        rough: f32::NEG_INFINITY,
        rent: i64::MIN,
        rooms: 3,
        posts: 12,
        idle: 0,
        people: 20,
    };
    hostile.quarters[3].report = Report {
        worth: -4.2,
        rough: 9.5,
        rent: 0,
        rooms: 0,
        posts: 0,
        idle: 0,
        people: 0,
    };

    let bridge = CitySocietyBridge::from_city(&hostile);
    assert_eq!(bridge.quarter_count(), 4);
    assert_eq!(bridge.total_population(), 30);
    assert_eq!(bridge.timeline().city().total_delta_cents(), 0);
    assert_eq!(bridge.timeline().city().quarters[0].day, 5);

    // Pop == 0 quarters must carry zero rent, wage, food production, and food stock.
    let q1_tc = bridge.timeline().city().quarters[1];
    assert_eq!(q1_tc.daily_rent_cents, 0);
    assert_eq!(q1_tc.daily_wages_cents, 0);
    assert_eq!(q1_tc.daily_food_produced, 0);
    assert_eq!(q1_tc.food_stock, 0);
    assert_eq!(bridge.snapshots()[1].daily_rent_cents, 0);
    assert_eq!(bridge.snapshots()[3].rough, 1.0);
    assert_eq!(bridge.snapshots()[3].worth, 0.1);

    for snap in bridge.snapshots() {
        assert_valid_snapshot(snap);
    }
    let mood = bridge.mean_ambient_mood();
    assert_valid_dual_culture(&mood, 0);

    let hostile_diff = bridge.forecast_policy(
        90,
        &EventSchedule::default(),
        &[CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 10_000,
        }],
    );
    assert!(hostile_diff.is_cash_conserved());

    // 3. Zero-population populated-quarter shell yields zero ambient mood cleanly.
    for q in &mut hostile.quarters {
        q.report.people = 0;
    }
    let ghost_bridge = CitySocietyBridge::from_city(&hostile);
    assert_eq!(ghost_bridge.total_population(), 0);
    assert_eq!(ghost_bridge.mean_ambient_mood(), DualCultureField::default());
    assert_eq!(ghost_bridge.timeline().city().total_delta_cents(), 0);
}
