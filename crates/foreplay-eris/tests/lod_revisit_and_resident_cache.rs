// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Regression and invariant tests for:
//! - P0 `TwoTierCity::visit_quarter` mid-day snapshot revisit rebasing
//! - Bounded `TwoTierCity::compact_delta_log` compaction and snapshot cursor remapping
//! - Exact-conserving `TwoTierCity::step_day_coupled` food trade and migration
//! - O(1) `ResidentCity` cold telemetry cache bit-for-bit parity with zero cold unfolds

use foreplay_eris::living::life::{DAY, HOUR, Job, MINUTE};
use foreplay_eris::living::lod::{
    CausalDelta, CohortQuarterSummary, CoupledDayStats, TwoTierCity,
};
use foreplay_eris::living::resident::{ColdQuarterSummary, QuarterState, ResidentCity};

/// Reads the `pub(crate)` `Job::settled` field from `Job`'s derived `Debug` format
/// so external integration tests can assert shift-settlement rebasing directly.
fn job_settled_day(job: &Job) -> u32 {
    let dbg = format!("{job:?}");
    dbg.rsplit_once("settled: ")
        .and_then(|(_, tail)| tail.trim_end_matches('}').trim().parse::<u32>().ok())
        .expect("Job Debug output contains settled field")
}

#[test]
fn p0_visit_quarter_midday_revisit_rebases_all_temporal_cursors_monotonically() {
    let mut city = TwoTierCity::new(73, 8, 240, 0);
    let q = 3usize;

    let (
        phase,
        before_trips,
        before_settled_jobs,
        before_since_mod,
        before_until_future,
        before_max_when,
    ) = {
        let w = city.visit_quarter(q);
        // Advance past the 14:00 morning shift settlement so jobs are settled and
        // workers are actively travelling across the quarter.
        w.advance(14 * HOUR + 5 * MINUTE);
        for _ in 0..360 {
            let trips = w
                .beings
                .iter()
                .filter(|b| b.alive && b.trip.is_some())
                .count();
            let settled = w.jobs.iter().filter(|j| job_settled_day(j) > 0).count();
            if trips >= 2 && settled > 0 && w.now % DAY > 0 {
                break;
            }
            w.advance(MINUTE);
        }

        let now = w.now;
        let phase = now % DAY;
        let trips = w
            .beings
            .iter()
            .filter(|b| b.alive && b.trip.is_some())
            .count();
        let settled = w.jobs.iter().filter(|j| job_settled_day(j) > 0).count();
        let since_mod: Vec<(usize, u32)> = w
            .beings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive)
            .map(|(i, b)| (i, b.since % DAY))
            .collect();
        let until_future: Vec<(usize, u32)> = w
            .beings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive && b.until >= now)
            .map(|(i, b)| (i, b.until % DAY))
            .collect();
        let max_when = w.book.events.iter().map(|e| e.when).max().unwrap_or(0);
        (phase, trips, settled, since_mod, until_future, max_when)
    };

    assert!(phase > 0, "expected non-zero mid-day circadian phase");
    assert!(before_trips >= 2, "expected active trips before unvisit");
    assert!(
        before_settled_jobs > 0,
        "expected settled jobs before unvisit"
    );

    city.unvisit_quarter(q);
    assert!(!city.is_live(q));
    assert!(city.conservation_invariants().is_exact());

    // Advance 10 background days with a mid-gap migration so post-snapshot deltas replay.
    for day in 0..10 {
        city.step_day_background(2);
        if day == 4 {
            let (moved, _) = city.migrate(q, 4, 3, 15_000);
            assert!(moved > 0, "expected mid-gap migration");
        }
    }
    assert!(city.conservation_invariants().is_exact());

    {
        let w = city.visit_quarter(q);
        assert_eq!(
            w.now % DAY,
            phase,
            "circadian time-of-day phase must be preserved across 10-day background jump"
        );
        let cur_day = w.now / DAY;
        assert_eq!(cur_day, 10, "revisited day must match 10 background days");

        let mut surviving_trips = 0usize;
        for b in &w.beings {
            if !b.alive {
                continue;
            }
            assert!(
                b.since <= w.now,
                "b.since {} exceeded w.now {}",
                b.since,
                w.now
            );
            assert!(
                w.now.saturating_sub(b.since) <= 2 * DAY,
                "b.since {} was left stale behind w.now {}",
                b.since,
                w.now
            );
            assert!(b.felt <= w.now, "b.felt {} exceeded w.now {}", b.felt, w.now);
            assert!(
                w.now.saturating_sub(b.felt) <= DAY,
                "b.felt {} lagged >1 day behind w.now {}",
                b.felt,
                w.now
            );
            if let Some(trip) = &b.trip {
                surviving_trips += 1;
                assert!(
                    trip.left <= w.now,
                    "trip.left {} exceeded w.now {}",
                    trip.left,
                    w.now
                );
                assert!(
                    trip.arrive >= w.now,
                    "trip.arrive {} fell behind w.now {}",
                    trip.arrive,
                    w.now
                );
            }
        }
        assert!(
            surviving_trips > 0,
            "expected active trips to survive mid-day snapshot revisit"
        );

        for &(idx, expected_mod) in &before_since_mod {
            if idx < w.beings.len() && w.beings[idx].alive {
                assert_eq!(
                    w.beings[idx].since % DAY,
                    expected_mod,
                    "being {idx} since phase shifted across revisit"
                );
            }
        }
        for &(idx, expected_mod) in &before_until_future {
            if idx < w.beings.len() && w.beings[idx].alive {
                assert!(
                    w.beings[idx].until >= w.now,
                    "being {idx} future until {} fell behind w.now {}",
                    w.beings[idx].until,
                    w.now
                );
                assert_eq!(
                    w.beings[idx].until % DAY,
                    expected_mod,
                    "being {idx} until phase shifted across revisit"
                );
            }
        }

        let mut checked_jobs = 0usize;
        for j in &w.jobs {
            let settled = job_settled_day(j);
            if settled > 0 || j.holder.is_some() {
                checked_jobs += 1;
                assert!(
                    settled >= cur_day - 1,
                    "job settled day {settled} lagged behind cur_day {cur_day}"
                );
            }
        }
        assert!(checked_jobs > 0, "expected settled or held jobs to verify");

        let mut prev_when = 0u32;
        for ev in w.book.events.iter() {
            assert!(
                ev.when >= prev_when,
                "chronicle timestamp {} regressed below {}",
                ev.when,
                prev_when
            );
            assert!(
                ev.when <= w.now,
                "chronicle timestamp {} exceeded w.now {}",
                ev.when,
                w.now
            );
            prev_when = ev.when;
        }
        assert!(
            prev_when >= before_max_when,
            "chronicle tip {} regressed below pre-unvisit tip {}",
            prev_when,
            before_max_when
        );

        // Advancing forward after revisit must keep timestamps monotonic and clock forward.
        let now_before_step = w.now;
        w.advance(HOUR);
        assert_eq!(w.now, now_before_step + HOUR);
        let mut prev_after = 0u32;
        for ev in w.book.events.iter() {
            assert!(
                ev.when >= prev_after,
                "post-advance chronicle timestamp {} regressed below {}",
                ev.when,
                prev_after
            );
            prev_after = ev.when;
        }
    }

    city.unvisit_quarter(q);
    assert!(
        city.conservation_invariants().is_exact(),
        "conservation failed after mid-day revisit round-trip: {:?}",
        city.conservation_invariants()
    );
}

#[test]
fn compact_delta_log_bounds_memory_and_replays_cleanly() {
    let mut city = TwoTierCity::new(101, 16, 150, 0);

    for day in 0..40usize {
        city.step_day_background(4);
        let from = day % 16;
        let to = (day + 5) % 16;
        city.migrate(from, to, 2, 5_000);
        if day == 5 {
            // Early snapshot whose cursor will be dropped during compaction.
            let _ = city.visit_quarter(2);
            city.unvisit_quarter(2);
        }
        if day == 38 {
            // Late snapshot whose cursor remains within the retained tail.
            let _ = city.visit_quarter(5);
            city.unvisit_quarter(5);
        }
    }

    let len_before = city.delta_log_len();
    let bytes_before = city.estimated_tier1_bytes();
    assert!(
        len_before > 16 * 4,
        "expected >64 deltas before compaction, got {len_before}"
    );

    let dropped = city.compact_delta_log(4);
    assert!(dropped > 0, "expected compaction to drop old entries");
    assert!(
        city.delta_log_len() <= 16 * 4,
        "delta_log_len {} exceeded 16 * 4",
        city.delta_log_len()
    );
    assert_eq!(city.delta_log_len() + dropped, len_before);
    assert!(
        city.estimated_tier1_bytes() < bytes_before,
        "tier-1 byte footprint did not shrink ({} vs {})",
        city.estimated_tier1_bytes(),
        bytes_before
    );
    // Repeated compaction at the same cap is a no-op.
    assert_eq!(city.compact_delta_log(4), 0);

    for q in 0..16 {
        let deltas = city.quarter_deltas(q);
        assert!(
            deltas.len() <= 4,
            "quarter {q} retained {} deltas (> 4)",
            deltas.len()
        );
        for pair in deltas.windows(2) {
            assert!(
                pair[0].day() <= pair[1].day(),
                "quarter {q} compacted deltas out of chronological order"
            );
        }
    }

    // Visit early-snapshotted, late-snapshotted, and cold quarters after compaction.
    for q in [2usize, 5, 9] {
        let expected_money = city.summary(q).total_money_cents;
        {
            let w = city.visit_quarter(q);
            assert_eq!(w.all_money(), expected_money);
            let mut prev = 0u32;
            for ev in w.book.events.iter() {
                assert!(ev.when >= prev);
                prev = ev.when;
            }
            w.advance(HOUR);
        }
        city.unvisit_quarter(q);
    }

    assert!(
        city.conservation_invariants().is_exact(),
        "conservation failed after compaction + revisit: {:?}",
        city.conservation_invariants()
    );
}

#[test]
fn step_day_coupled_trades_food_migrates_and_conserves_exactly() {
    assert_eq!(core::mem::size_of::<CohortQuarterSummary>(), 112);
    assert_eq!(core::mem::size_of::<CausalDelta>(), 16);

    let mut city = TwoTierCity::new(202, 12, 150, 0);

    // Seed explicit surplus and deficit quarters through live Tier-0 markets -> Tier 1.
    for &(q, food) in &[(0usize, 4_000.0f32), (1, 0.0), (2, 10.0), (3, 3_500.0)] {
        {
            let w = city.visit_quarter(q);
            if let Some(m) = w.markets.first_mut() {
                m.food = food;
            }
        }
        city.unvisit_quarter(q);
    }

    let init = city.conservation_invariants();
    assert!(init.is_exact());

    let day1: CoupledDayStats = city.step_day_coupled(4);
    assert!(
        day1.food_traded_units > 0 || day1.migrants_moved > 0,
        "expected coupled food trade or migration on day 1: {day1:?}"
    );
    assert!(
        day1.food_traded_units > 0,
        "expected surplus quarters to trade food to deficit quarters: {day1:?}"
    );
    assert_eq!(day1.trade_value_cents, (day1.food_traded_units as i64) * 290);
    let after1 = city.conservation_invariants();
    assert!(after1.is_exact(), "conservation drifted after day 1: {after1:?}");
    assert_eq!(after1.total_money_cents, init.expected_money_cents);

    let mut total_traded = day1.food_traded_units;
    let mut total_migrants = u64::from(day1.migrants_moved);
    for _ in 0..5 {
        let s = city.step_day_coupled(4);
        total_traded += s.food_traded_units;
        total_migrants += u64::from(s.migrants_moved);
        let c = city.conservation_invariants();
        assert!(c.is_exact(), "conservation drifted during coupled run: {c:?}");
        assert_eq!(c.total_money_cents, init.expected_money_cents);
    }
    assert!(total_traded > 0, "expected cumulative food trade");
    assert!(total_migrants > 0, "expected opportunity-driven migration");

    // Verify thread-count determinism (1 thread vs 4 threads).
    let mut a = TwoTierCity::new(909, 16, 150, 0);
    let mut b = TwoTierCity::new(909, 16, 150, 0);
    for _ in 0..5 {
        assert_eq!(a.step_day_coupled(1), b.step_day_coupled(4));
    }
    assert_eq!(a.state_hash(), b.state_hash());
    assert!(a.conservation_invariants().is_exact());
    assert!(b.conservation_invariants().is_exact());
}

#[test]
fn resident_city_cold_cache_exact_parity_before_cold_and_after_hydrate() {
    let mut city = ResidentCity::from_city_params(6, 50, 4242);
    city.cores = 2;
    city.advance_day_resident(DAY as f64);

    let before_living = city.total_living();
    let before_money = city.all_money();
    let before_events = city.total_events();
    let before_digest = city.state_digest();
    assert!(before_living > 0);
    assert!(before_events > 0);
    assert_eq!(city.cold_unfold_reads(), 0);

    // Evict half the quarters (mixed Live + Cold).
    for q in [0usize, 2, 4] {
        let cold_bytes = city.evict_cold(q).expect("evict half");
        assert!(cold_bytes > 0);
        assert!(city.quarters[q].is_cold());
        let cached: ColdQuarterSummary = city.quarters[q]
            .cold_summary()
            .expect("cold quarter must carry cached summary");
        assert!(matches!(
            city.quarters[q].state,
            QuarterState::Cold { summary, .. } if summary == cached
        ));
    }

    assert_eq!(city.live_count(), 3);
    assert_eq!(city.cold_count(), 3);
    assert_eq!(city.total_living(), before_living);
    assert_eq!(city.all_money(), before_money);
    assert_eq!(city.total_events(), before_events);
    assert_eq!(city.state_digest(), before_digest);
    assert_eq!(city.cold_unfold_reads(), 0);

    // Evict remaining quarters so all 6 are Cold; repeated telemetry reads must stay O(1)
    // and never hydrate or mutate cold state.
    for q in [1usize, 3, 5] {
        city.evict_cold(q).expect("evict remaining");
    }
    assert_eq!(city.live_count(), 0);
    assert_eq!(city.cold_count(), 6);

    let mut sum_living = 0usize;
    let mut sum_money = 0i64;
    let mut sum_events = 0usize;
    for q in &city.quarters {
        let s = q.cold_summary().expect("all quarters are cold");
        sum_living += s.living;
        sum_money += s.money;
        sum_events += s.events;
    }
    assert_eq!(sum_living, before_living);
    assert_eq!(sum_money, before_money);
    assert_eq!(sum_events, before_events);

    for _ in 0..5 {
        assert_eq!(city.total_living(), before_living);
        assert_eq!(city.all_money(), before_money);
        assert_eq!(city.total_events(), before_events);
        assert_eq!(city.state_digest(), before_digest);
    }
    assert_eq!(city.cold_unfold_reads(), 0);
    assert_eq!(city.cold_count(), 6);

    // Re-hydrate all quarters and verify bit-for-bit identity across the full round-trip.
    for q in 0..city.quarters.len() {
        city.hydrate_cold(q).expect("hydrate");
        assert!(city.quarters[q].is_live());
        assert!(city.quarters[q].cold_summary().is_none());
    }
    assert_eq!(city.live_count(), 6);
    assert_eq!(city.cold_count(), 0);
    assert_eq!(city.total_living(), before_living);
    assert_eq!(city.all_money(), before_money);
    assert_eq!(city.total_events(), before_events);
    assert_eq!(city.state_digest(), before_digest);
    assert_eq!(city.cold_unfold_reads(), 0);
}
