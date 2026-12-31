// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Counterfactual branching, checkpoint/rewind bit-exactness, zero-sum cash
//! conservation, and 10M-person 365-day oracle benchmark for `TimeCrystalTimeline`.

use foreplay_eris::society::{
    CounterfactualShock, EventSchedule, RareEvent, RareEventKind, TimeCrystalCity,
    TimeCrystalQuarter, TimeCrystalTimeline,
};
use std::hint::black_box;
use std::time::Instant;

fn make_scheduled_events(count: usize, max_day: u32) -> EventSchedule {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 32
    };
    let span = u64::from(max_day).max(1);
    let events: Vec<RareEvent> = (0..count)
        .map(|_| {
            let day = 1 + (next_u64() % span) as u32;
            let kind = match next_u64() % 6 {
                0 => RareEventKind::Birth,
                1 => RareEventKind::Death,
                2 => RareEventKind::MajorCrash,
                3 => RareEventKind::Shortage {
                    units: 1 + (next_u64() % 3) as u32,
                },
                4 => RareEventKind::MigrationIn {
                    people: 1 + (next_u64() % 2) as u32,
                },
                _ => RareEventKind::MigrationOut {
                    people: 1 + (next_u64() % 2) as u32,
                },
            };
            RareEvent { day, kind }
        })
        .collect();
    EventSchedule::from_vec(events)
}

#[test]
fn counterfactual_fork_rewind_and_zero_sum_conservation() {
    let city = TimeCrystalCity::metropolis(6, 1_000);
    let mut tl = TimeCrystalTimeline::new(city);

    // Initial checkpoint 0 and seeded 6-slot macro KPI ledger.
    assert_eq!(tl.checkpoint_count(), 1);
    assert_eq!(tl.audit_ledger().tick(), 0);
    assert_eq!(tl.audit_ledger().state(), &[6_000, 30_000_000, 150_000_000, 0, 0, 0]);
    let cp0_city = tl.city().clone();
    let cp0_hash = tl.checksum();
    let cp0_ledger_hash = tl.audit_ledger().checksum();

    // OOB checkpoint queries must fail cleanly without mutation.
    assert!(!tl.rewind_to_checkpoint(1));
    assert!(!tl.rewind_to_checkpoint(999));
    assert!(tl.fork_at_checkpoint(1).is_none());
    assert!(tl.fork_at_checkpoint(usize::MAX).is_none());
    assert_eq!(tl.checksum(), cp0_hash);

    let sched = EventSchedule::from_events(&[
        RareEvent { day: 3, kind: RareEventKind::MajorCrash },
        RareEvent { day: 7, kind: RareEventKind::Birth },
        RareEvent { day: 15, kind: RareEventKind::Shortage { units: 25 } },
        RareEvent { day: 22, kind: RareEventKind::MigrationIn { people: 10 } },
    ]);

    tl.step_days(10, &sched);
    assert_eq!(tl.city().total_delta_cents(), 0);
    assert_eq!(tl.audit_ledger().state()[5], 10);
    assert_eq!(tl.audit_ledger().state()[4], 6, "6 quarters x 1 MajorCrash on day 3");

    let cp1 = tl.checkpoint();
    assert_eq!(cp1, 1);
    assert_eq!(tl.checkpoint_count(), 2);
    let cp1_city = tl.city().clone();
    let cp1_hash = tl.checksum();
    let cp1_ledger_hash = tl.audit_ledger().checksum();

    // Exercise all 5 CounterfactualShock variants (including modulo targeting & clamping).
    tl.apply_shock(CounterfactualShock::WageDelta {
        quarter_mod: 2,
        delta_cents: 15_000,
    });
    for q in &tl.city().quarters {
        let expected = if q.town % 2 == 0 { 135_000 } else { 120_000 };
        assert_eq!(q.daily_wages_cents, expected);
    }

    tl.apply_shock(CounterfactualShock::RentDelta {
        quarter_mod: 3,
        delta_cents: -20_000,
    });
    for q in &tl.city().quarters {
        let expected = if q.town % 3 == 0 { 75_000 } else { 95_000 };
        assert_eq!(q.daily_rent_cents, expected);
    }

    tl.apply_shock(CounterfactualShock::FoodProductionDelta {
        quarter_mod: 2,
        delta_units: -500,
    });
    for q in &tl.city().quarters {
        let expected = if q.town % 2 == 0 { 0 } else { 220 };
        assert_eq!(q.daily_food_produced, expected);
    }

    let hh_before: i128 = tl
        .city()
        .quarters
        .iter()
        .map(|q| i128::from(q.households_cents))
        .sum();
    tl.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: 500_000,
    });
    assert_eq!(tl.city().total_delta_cents(), 0);
    tl.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: -100_000,
    });
    assert_eq!(tl.city().total_delta_cents(), 0);
    let hh_after: i128 = tl
        .city()
        .quarters
        .iter()
        .map(|q| i128::from(q.households_cents))
        .sum();
    assert_eq!(hh_after - hh_before, 6 * 400_000);

    tl.apply_shock(CounterfactualShock::CitywideRationShock { units_lost: 0 });
    assert!(tl.city().quarters.iter().all(|q| q.shortages == 0));
    tl.apply_shock(CounterfactualShock::CitywideRationShock { units_lost: 10_000 });
    assert!(
        tl.city()
            .quarters
            .iter()
            .all(|q| q.food_stock == 0 && q.shortages == 1),
        "ration shock hitting 0 must increment shortages on each quarter"
    );

    tl.step_days(15, &sched);
    let cp2 = tl.checkpoint();
    assert_eq!(cp2, 2);
    assert_eq!(tl.city().total_delta_cents(), 0);
    assert_ne!(tl.checksum(), cp1_hash);

    // Fork at cp1, verify bit-exact match, diverge independently, and rewind fork to 0.
    let mut fork = tl.fork_at_checkpoint(cp1).expect("cp1 must exist");
    assert_eq!(fork.city().quarters, cp1_city.quarters);
    assert_eq!(fork.checksum(), cp1_hash);
    assert_eq!(fork.audit_ledger().checksum(), cp1_ledger_hash);

    let pre_fork_step_main_hash = tl.checksum();
    fork.apply_shock(CounterfactualShock::WageDelta {
        quarter_mod: 0,
        delta_cents: -1_000_000,
    });
    assert!(fork.city().quarters.iter().all(|q| q.daily_wages_cents == 0));
    fork.step_days(15, &sched);
    assert_eq!(tl.checksum(), pre_fork_step_main_hash, "fork mutation must not alter parent");
    assert_ne!(fork.checksum(), tl.checksum());
    let branch_diff = TimeCrystalTimeline::diff_cities(tl.city(), fork.city());
    assert!(branch_diff.is_cash_conserved());
    assert_ne!(branch_diff.delta_households_cents, 0);

    assert!(fork.rewind_to_checkpoint(0));
    assert_eq!(fork.city().quarters, cp0_city.quarters);
    assert_eq!(fork.checksum(), cp0_hash);
    assert_eq!(fork.audit_ledger().checksum(), cp0_ledger_hash);

    // Rewind main timeline to cp1, verifying bit-exact restoration and truncation of cp2.
    assert!(tl.rewind_to_checkpoint(cp1));
    assert_eq!(tl.checkpoint_count(), 2);
    assert_eq!(tl.city().quarters, cp1_city.quarters);
    assert_eq!(tl.checksum(), cp1_hash);
    assert_eq!(tl.audit_ledger().checksum(), cp1_ledger_hash);
    assert!(!tl.rewind_to_checkpoint(cp2), "rewound checkpoints must be truncated");
    assert!(tl.fork_at_checkpoint(cp2).is_none());

    // Rewind all the way back to initial checkpoint 0.
    assert!(tl.rewind_to_checkpoint(0));
    assert_eq!(tl.checkpoint_count(), 1);
    assert_eq!(tl.city().quarters, cp0_city.quarters);
    assert_eq!(tl.checksum(), cp0_hash);
    assert_eq!(tl.audit_ledger().checksum(), cp0_ledger_hash);

    // Extreme TreasuryStimulus near i64::MAX and i64::MIN must preserve zero-sum cash conservation.
    let extreme_city = TimeCrystalCity {
        quarters: vec![
            TimeCrystalQuarter::new(0, 100, 100, 20, 10, 5, i64::MAX - 10, 1_000_000),
            TimeCrystalQuarter::new(1, 100, 100, 20, 10, 5, 1_000_000, i64::MAX - 7),
            TimeCrystalQuarter::new(2, 100, 100, 20, 10, 5, i64::MIN + 50, i64::MAX),
        ],
    };
    let mut extreme = TimeCrystalTimeline::new(extreme_city);
    extreme.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: i64::MAX,
    });
    assert_eq!(extreme.city().total_delta_cents(), 0);
    assert_eq!(extreme.city().quarters[0].households_cents, i64::MAX);
    assert_eq!(extreme.city().quarters[0].merchants_cents, 999_990);

    extreme.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: i64::MIN,
    });
    assert_eq!(extreme.city().total_delta_cents(), 0);
    assert_eq!(extreme.city().quarters[1].merchants_cents, i64::MAX);

    extreme.apply_shock(CounterfactualShock::WageDelta {
        quarter_mod: 0,
        delta_cents: i64::MAX,
    });
    extreme.apply_shock(CounterfactualShock::RentDelta {
        quarter_mod: 0,
        delta_cents: i64::MIN,
    });
    extreme.apply_shock(CounterfactualShock::FoodProductionDelta {
        quarter_mod: 0,
        delta_units: i32::MAX,
    });
    extreme.apply_shock(CounterfactualShock::FoodProductionDelta {
        quarter_mod: 0,
        delta_units: i32::MIN,
    });
    assert_eq!(extreme.city().total_delta_cents(), 0);

    // Empty city (0 quarters) must never panic across all operations.
    let mut empty = TimeCrystalTimeline::new(TimeCrystalCity::default());
    empty.step_days(0, &sched);
    empty.step_days(30, &sched);
    empty.apply_shock(CounterfactualShock::WageDelta {
        quarter_mod: 0,
        delta_cents: 1_000,
    });
    empty.apply_shock(CounterfactualShock::RentDelta {
        quarter_mod: 2,
        delta_cents: -500,
    });
    empty.apply_shock(CounterfactualShock::FoodProductionDelta {
        quarter_mod: 0,
        delta_units: -50,
    });
    empty.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: i64::MAX,
    });
    empty.apply_shock(CounterfactualShock::CitywideRationShock { units_lost: 500 });
    let ecp = empty.checkpoint();
    let (eb, ef, ed) = empty.simulate_counterfactual(
        30,
        &sched,
        &[CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 10_000,
        }],
    );
    assert!(eb.quarters.is_empty() && ef.quarters.is_empty());
    assert!(ed.is_cash_conserved());
    assert_eq!(ed.baseline_day, 0);
    assert_eq!(ed.fork_day, 0);
    assert_eq!(ed.delta_population, 0);
    assert!(empty.fork_at_checkpoint(ecp).is_some());
    assert!(empty.rewind_to_checkpoint(0));
    assert!(!empty.rewind_to_checkpoint(ecp));
}

#[test]
fn metropolis_10m_365_day_counterfactual_bench() {
    let city = TimeCrystalCity::metropolis(4_000, 2_500);
    assert_eq!(city.total_population(), 10_000_000);
    let timeline = TimeCrystalTimeline::new(city);
    let pre_hash = timeline.checksum();

    let sched = make_scheduled_events(10_000, 365);
    assert_eq!(sched.len(), 10_000);

    let shocks = [
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 25_000,
        },
        CounterfactualShock::FoodProductionDelta {
            quarter_mod: 2,
            delta_units: -120,
        },
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 1_000_000,
        },
    ];

    let t0 = Instant::now();
    let (baseline_end, fork_end, diff) = timeline.simulate_counterfactual(365, &sched, &shocks);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    black_box((&baseline_end, &fork_end, &diff));

    // Must not mutate the source timeline.
    assert_eq!(timeline.checksum(), pre_hash);

    // Exact cash conservation and realistic macro divergence.
    assert_eq!(diff.baseline_day, 365);
    assert_eq!(diff.fork_day, 365);
    assert!(diff.is_cash_conserved());
    assert_eq!(baseline_end.total_delta_cents(), 0);
    assert_eq!(fork_end.total_delta_cents(), 0);
    assert_eq!(
        diff.delta_households_cents, 40_500_000_000,
        "4k quarters x (1M stimulus + 365 x 25k wage boost)"
    );
    assert_eq!(
        diff.delta_merchants_cents, -40_500_000_000,
        "zero-sum household gain must equal merchant outflow"
    );
    assert!(
        diff.delta_shortages > 0,
        "halved-quarter food production cut must trigger additional shortages: {}",
        diff.delta_shortages
    );
    assert!(
        diff.delta_food_stock < 0,
        "food production cut must reduce end-of-year food stock: {}",
        diff.delta_food_stock
    );

    println!(
        "TimeCrystalTimeline 10M-person 365d counterfactual (4k quarters, 10k events): \
         {elapsed_ms:.3}ms | d_hh={}c d_merch={}c d_shortages={} drift=0c",
        diff.delta_households_cents, diff.delta_merchants_cents, diff.delta_shortages
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            elapsed_ms < 50.0,
            "10M 365-day counterfactual breached 50ms budget: {elapsed_ms:.3}ms"
        );
    }
}

#[test]
fn counterfactual_compiled_batches_match_scheduled_bit_for_bit() {
    // Same-day saturation boundary events: population hitting 0 then rebounding,
    // population hitting u32::MAX then dropping, and zero-unit/overflow shortages.
    let sched = EventSchedule::from_events(&[
        RareEvent { day: 1, kind: RareEventKind::MigrationOut { people: 5 } },
        RareEvent { day: 1, kind: RareEventKind::Birth },
        RareEvent { day: 1, kind: RareEventKind::Shortage { units: 0 } },
        RareEvent { day: 1, kind: RareEventKind::Shortage { units: 10 } },
        RareEvent { day: 1, kind: RareEventKind::MajorCrash },
        RareEvent { day: 2, kind: RareEventKind::MigrationIn { people: 10 } },
        RareEvent { day: 2, kind: RareEventKind::Death },
        RareEvent { day: 2, kind: RareEventKind::MajorCrash },
        RareEvent { day: 2, kind: RareEventKind::MajorCrash },
        RareEvent { day: 5, kind: RareEventKind::Shortage { units: u32::MAX } },
        RareEvent { day: 5, kind: RareEventKind::Shortage { units: 100 } },
    ]);

    let city = TimeCrystalCity {
        quarters: vec![
            TimeCrystalQuarter::new(0, 2, 15, 10, 1_000, 500, 10_000, 50_000),
            TimeCrystalQuarter::new(1, u32::MAX - 2, 100, 10, 1_000, 500, 10_000, 50_000),
            TimeCrystalQuarter::new(2, 500, 500, 120, 2_000, 1_500, 20_000, 40_000),
        ],
    };
    let shocks = [
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 500,
        },
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 5_000,
        },
    ];

    let tl = TimeCrystalTimeline::new(city.clone());
    let (base_fast, fork_fast, diff) = tl.simulate_counterfactual(10, &sched, &shocks);

    // Reference: step_days_scheduled directly on baseline and shocked fork.
    let mut base_ref = city.clone();
    base_ref.step_days_scheduled(10, &sched);

    let mut fork_tl = TimeCrystalTimeline::new(city);
    for &s in &shocks {
        fork_tl.apply_shock(s);
    }
    fork_tl.step_days(10, &sched);

    assert_eq!(base_fast.quarters, base_ref.quarters, "baseline must match step_days_scheduled bit-for-bit");
    assert_eq!(fork_fast.quarters, fork_tl.city().quarters, "fork must match step_days_scheduled bit-for-bit");
    assert!(diff.is_cash_conserved());

    // Heterogeneous-day city fallback parity.
    let mut hetero = TimeCrystalCity::metropolis(4, 500);
    hetero.quarters[0].day = 0;
    hetero.quarters[1].day = 1;
    hetero.quarters[2].day = u32::MAX - 1;
    hetero.quarters[3].day = u32::MAX;

    let h_tl = TimeCrystalTimeline::new(hetero.clone());
    let (hb, hf, hd) = h_tl.simulate_counterfactual(5, &sched, &shocks);
    let mut hb_ref = hetero;
    hb_ref.step_days_scheduled(5, &sched);
    assert_eq!(hb.quarters, hb_ref.quarters);
    assert!(hd.is_cash_conserved());
    assert_eq!(hf.total_delta_cents(), 0);

    // Parallel-threshold bit-exact parity check (256 quarters x ~300 event days >= 64k work).
    let par_city = TimeCrystalCity::metropolis(256, 1_500);
    let par_sched = make_scheduled_events(1_500, 300);
    let par_tl = TimeCrystalTimeline::new(par_city.clone());
    let (par_base, par_fork, par_diff) =
        par_tl.simulate_counterfactual(300, &par_sched, &shocks);
    let mut par_base_ref = par_city.clone();
    par_base_ref.step_days_scheduled(300, &par_sched);
    let mut par_fork_ref = TimeCrystalTimeline::new(par_city);
    for &s in &shocks {
        par_fork_ref.apply_shock(s);
    }
    par_fork_ref.step_days(300, &par_sched);
    assert_eq!(par_base.quarters, par_base_ref.quarters);
    assert_eq!(par_fork.quarters, par_fork_ref.city().quarters);
    assert!(par_diff.is_cash_conserved());
}
