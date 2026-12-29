// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parity, edge-case, and scale tests for [`EventSchedule`],
//! [`TimeCrystalQuarter::fast_forward_scheduled`], and
//! [`TimeCrystalCity::step_days_scheduled`].

use foreplay_eris::society::{
    EventSchedule, RareEvent, RareEventKind, TimeCrystalCity, TimeCrystalQuarter,
};
use std::hint::black_box;
use std::time::Instant;

fn make_unsorted_events(count: usize, max_day: u32) -> Vec<RareEvent> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        state
    };
    let span = u64::from(max_day).saturating_add(1);
    (0..count)
        .map(|_| {
            let day = (next_u64() % span) as u32;
            let kind = match next_u64() % 6 {
                0 => RareEventKind::Birth,
                1 => RareEventKind::Death,
                2 => RareEventKind::MajorCrash,
                3 => RareEventKind::Shortage { units: 1 + (next_u64() % 3) as u32 },
                4 => RareEventKind::MigrationIn { people: 1 + (next_u64() % 2) as u32 },
                _ => RareEventKind::MigrationOut { people: 1 + (next_u64() % 2) as u32 },
            };
            RareEvent { day, kind }
        })
        .collect()
}

fn assert_all_four_match(base: TimeCrystalQuarter, days: u32, raw: &[RareEvent], label: &str) {
    let schedule = EventSchedule::from_events(raw);
    assert_eq!(schedule, EventSchedule::from_vec(raw.to_vec()), "{label}: from_events == from_vec");

    let mut bulk_raw = base;
    let mut bulk_sched = base;
    let mut step_raw = base;
    let mut step_sched = base;

    bulk_raw.fast_forward(days, raw);
    bulk_sched.fast_forward_scheduled(days, &schedule);
    for _ in 0..days {
        step_raw.fast_forward(1, raw);
        step_sched.fast_forward_scheduled(1, &schedule);
    }

    assert_eq!(bulk_sched, bulk_raw, "{label}: bulk scheduled != bulk raw");
    assert_eq!(bulk_sched, step_raw, "{label}: bulk scheduled != N x raw(1)");
    assert_eq!(step_sched, step_raw, "{label}: N x scheduled(1) != N x raw(1)");
    assert_eq!(bulk_sched.delta_cents(), 0, "{label}: conservation drift");
}

#[test]
fn quarter_size_stays_80_bytes_and_schedule_boundaries() {
    assert_eq!(std::mem::size_of::<TimeCrystalQuarter>(), 80);

    let empty = EventSchedule::from_events(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.as_slice().is_empty());
    assert!(empty.in_window(0, 30).is_empty());
    assert!(empty.in_window(10, 10).is_empty());
    assert!(empty.in_window(20, 5).is_empty());

    // Duplicate same-day events must preserve exact input relative order.
    let raw = [
        RareEvent { day: 30, kind: RareEventKind::MigrationOut { people: 2 } },
        RareEvent { day: 5, kind: RareEventKind::Birth },
        RareEvent { day: 0, kind: RareEventKind::MajorCrash },
        RareEvent { day: 5, kind: RareEventKind::Shortage { units: 7 } },
        RareEvent { day: 5, kind: RareEventKind::Death },
        RareEvent { day: 31, kind: RareEventKind::Birth },
        RareEvent { day: u32::MAX, kind: RareEventKind::MajorCrash },
    ];
    let sched = EventSchedule::from_events(&raw);
    assert_eq!(sched.len(), raw.len());
    assert!(!sched.is_empty());

    let day5 = sched.in_window(4, 5);
    assert_eq!(
        day5,
        &[
            RareEvent { day: 5, kind: RareEventKind::Birth },
            RareEvent { day: 5, kind: RareEventKind::Shortage { units: 7 } },
            RareEvent { day: 5, kind: RareEventKind::Death },
        ],
        "stable sort must keep duplicate same-day order"
    );
    // Strict lower bound (after_day excluded), inclusive upper bound (through_day included).
    let window_0_30 = sched.in_window(0, 30);
    assert_eq!(window_0_30.len(), 4);
    assert!(window_0_30.iter().all(|e| e.day > 0 && e.day <= 30));
    assert!(sched.in_window(30, 30).is_empty());
    assert!(sched.in_window(30, 10).is_empty());
    assert!(sched.in_window(u32::MAX, u32::MAX).is_empty());
    assert_eq!(
        sched.in_window(u32::MAX - 1, u32::MAX),
        &[RareEvent { day: u32::MAX, kind: RareEventKind::MajorCrash }]
    );
}

#[test]
fn scheduled_matches_fast_forward_and_single_step_all_edges() {
    let raw = [
        RareEvent { day: 30, kind: RareEventKind::MigrationIn { people: 5 } },
        RareEvent { day: 15, kind: RareEventKind::Birth },
        RareEvent { day: 0, kind: RareEventKind::MajorCrash },
        RareEvent { day: 3, kind: RareEventKind::Shortage { units: 40 } },
        RareEvent { day: 3, kind: RareEventKind::MigrationIn { people: 12 } },
        RareEvent { day: 3, kind: RareEventKind::Death },
        RareEvent { day: 3, kind: RareEventKind::MajorCrash },
        RareEvent { day: 31, kind: RareEventKind::Death },
    ];
    let base =
        TimeCrystalQuarter::new(0, 2_500, 5_000, 520, 300_000, 237_500, 12_500_000, 62_500_000);
    assert_all_four_match(base, 30, &raw, "unsorted+dups+boundaries");
    assert_all_four_match(base, 0, &raw, "days=0");
    assert_all_four_match(base, 30, &[], "empty schedule");

    // Verify boundary day 0 event excluded and boundary day 30 event included.
    let sched = EventSchedule::from_events(&raw);
    let mut q = base;
    q.fast_forward_scheduled(30, &sched);
    assert_eq!(q.incidents, 1, "day=0 MajorCrash excluded, day=3 MajorCrash included");
    assert_eq!(q.population, 2_500 + 12 - 1 + 1 + 5);

    // Day saturation at u32::MAX (must be a complete no-op even with day == u32::MAX event).
    let max_events = [
        RareEvent { day: u32::MAX - 1, kind: RareEventKind::Birth },
        RareEvent { day: u32::MAX, kind: RareEventKind::MajorCrash },
    ];
    let mut maxed = TimeCrystalQuarter::new(1, 1_000, 100, 0, 1_000, 500, 10_000, 10_000);
    maxed.day = u32::MAX;
    assert_all_four_match(maxed, 100, &max_events, "day=u32::MAX");
    let mut maxed_check = maxed;
    maxed_check.fast_forward_scheduled(100, &EventSchedule::from_events(&max_events));
    assert_eq!(maxed_check, maxed);

    // Approaching u32::MAX with clamped window.
    let mut near_max = TimeCrystalQuarter::new(1, 1_000, 100, 0, 1_000, 500, 10_000, 10_000);
    near_max.day = u32::MAX - 2;
    assert_all_four_match(near_max, 10, &max_events, "day=u32::MAX-2 clamped");

    // Multi-day starvation with intervening Shortage and MigrationIn.
    let starve_events = [
        RareEvent { day: 12, kind: RareEventKind::MigrationIn { people: 10 } },
        RareEvent { day: 3, kind: RareEventKind::Shortage { units: 4 } },
    ];
    let starve = TimeCrystalQuarter::new(2, 5, 10, 0, 0, 0, 0, 0);
    assert_all_four_match(starve, 30, &starve_events, "multi-day starvation");

    // Cash saturation near i64::MAX in both flow directions.
    let sat_hh =
        TimeCrystalQuarter::new(3, 500, 1_000, 100, 100, 0, i64::MAX - 10, 1_000);
    assert_all_four_match(sat_hh, 10, &raw, "households near i64::MAX");
    let sat_m =
        TimeCrystalQuarter::new(4, 500, 1_000, 100, 0, 100, 1_000, i64::MAX - 3);
    assert_all_four_match(sat_m, 10, &raw, "merchants near i64::MAX");
}

#[test]
fn city_step_days_scheduled_uniform_heterogeneous_and_empty() {
    let raw = make_unsorted_events(200, 35);
    let sched = EventSchedule::from_events(&raw);

    // Empty city and days=0.
    let mut empty = TimeCrystalCity { quarters: Vec::new() };
    empty.step_days_scheduled(10, &sched);
    assert!(empty.quarters.is_empty());

    // Uniform-day city (shared single binary-search slice path).
    let mut uniform_raw = TimeCrystalCity::metropolis(64, 2_500);
    let mut uniform_sched = uniform_raw.clone();
    uniform_raw.step_days(30, &raw);
    uniform_sched.step_days_scheduled(30, &sched);
    assert_eq!(uniform_sched.quarters, uniform_raw.quarters);
    assert_eq!(uniform_sched.total_delta_cents(), 0);
    uniform_sched.step_days_scheduled(0, &sched);
    assert_eq!(uniform_sched.quarters, uniform_raw.quarters);

    // Heterogeneous-day city (per-quarter binary-search path).
    let start_days = [0_u32, 1, 5, 10, 29, u32::MAX - 1, u32::MAX];
    let mut hetero_raw = TimeCrystalCity::metropolis(start_days.len(), 2_500);
    for (q, &d) in hetero_raw.quarters.iter_mut().zip(&start_days) {
        q.day = d;
    }
    let mut hetero_sched = hetero_raw.clone();
    hetero_raw.step_days(15, &raw);
    hetero_sched.step_days_scheduled(15, &sched);
    assert_eq!(hetero_sched.quarters, hetero_raw.quarters);
    assert_eq!(hetero_sched.total_delta_cents(), 0);
}

#[test]
fn scale_bench_scheduled_vs_scan_sort() {
    const QUARTERS: usize = 32;
    const DAYS: u32 = 30;
    const SIZES: [usize; 3] = [1_000, 10_000, 50_000];

    for &n in &SIZES {
        let raw = make_unsorted_events(n, 35);
        let t_build = Instant::now();
        let sched = EventSchedule::from_events(&raw);
        let build_us = t_build.elapsed().as_secs_f64() * 1e6;

        let base = TimeCrystalCity::metropolis(QUARTERS, 2_500);
        let mut city_raw = base.clone();
        let mut city_quarter_sched = base.clone();
        let mut city_sched = base;

        let t_raw = Instant::now();
        for _ in 0..DAYS {
            city_raw.step_days(1, &raw);
        }
        black_box(&city_raw);
        let raw_us = t_raw.elapsed().as_secs_f64() * 1e6;

        let t_q = Instant::now();
        for _ in 0..DAYS {
            for q in &mut city_quarter_sched.quarters {
                q.fast_forward_scheduled(1, &sched);
            }
        }
        black_box(&city_quarter_sched);
        let q_sched_us = t_q.elapsed().as_secs_f64() * 1e6;

        let t_c = Instant::now();
        for _ in 0..DAYS {
            city_sched.step_days_scheduled(1, &sched);
        }
        black_box(&city_sched);
        let c_sched_us = t_c.elapsed().as_secs_f64() * 1e6;

        assert_eq!(city_quarter_sched.quarters, city_raw.quarters, "n={n}: quarter parity");
        assert_eq!(city_sched.quarters, city_raw.quarters, "n={n}: city parity");
        assert_eq!(city_sched.total_delta_cents(), 0, "n={n}: zero-sum drift");

        let q_speedup = raw_us / q_sched_us.max(f64::MIN_POSITIVE);
        let c_speedup = raw_us / c_sched_us.max(f64::MIN_POSITIVE);
        println!(
            "TimeCrystal scale n={n:>6} ({QUARTERS}q x {DAYS}d): build={build_us:>7.1}us | \
             raw_scan_sort={raw_us:>9.1}us | quarter_sched={q_sched_us:>8.1}us ({q_speedup:>5.2}x) | \
             city_sched={c_sched_us:>8.1}us ({c_speedup:>5.2}x)"
        );
        if cfg!(not(debug_assertions)) {
            assert!(
                q_sched_us <= raw_us,
                "n={n}: quarter scheduled ({q_sched_us:.1}us) slower than raw scan+sort ({raw_us:.1}us)"
            );
            assert!(
                c_sched_us <= raw_us,
                "n={n}: city scheduled ({c_sched_us:.1}us) slower than raw scan+sort ({raw_us:.1}us)"
            );
        }
    }
}
