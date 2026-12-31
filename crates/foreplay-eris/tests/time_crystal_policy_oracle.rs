// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Policy oracle verification suite covering:
//! - Exact struct layout invariants (`TimeCrystalQuarter == 80 B`, `LedgerEntry == 32 B`)
//! - `Arc` CoW `TimeCrystalTimeline` checkpoints & independent forks
//! - Shared-baseline `evaluate_policy_batch` bit-exact parity & Pareto frontier
//! - `shock_sensitivity_gradient` finite-difference exactness & cash conservation
//! - Zero-sum `TimeCrystalCity::fast_forward_elastic` scarcity & surplus response
//! - `CausalLedger` forensic queries (`entries_for_cause`, `entries_for_slot`, `diff_ticks`)
//!   and `O(K)` prefix `fork_at` bit-exact parity

use foreplay_eris::society::causal_ledger::LedgerTickDiff;
use foreplay_eris::society::timeline::{PolicyCandidate, PolicyOutcome, ShockSensitivity};
use foreplay_eris::society::{
    CausalLedger, CounterfactualShock, EventSchedule, LedgerEntry, RareEvent, RareEventKind,
    TimeCrystalCity, TimeCrystalQuarter, TimeCrystalTimeline,
};

fn make_deterministic_schedule(count: usize, max_day: u32) -> EventSchedule {
    let mut state = 0x517c_c1b7_2722_0a95_u64;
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
                    units: 1 + (next_u64() % 4) as u32,
                },
                4 => RareEventKind::MigrationIn {
                    people: 1 + (next_u64() % 3) as u32,
                },
                _ => RareEventKind::MigrationOut {
                    people: 1 + (next_u64() % 3) as u32,
                },
            };
            RareEvent { day, kind }
        })
        .collect();
    EventSchedule::from_vec(events)
}

fn total_households(city: &TimeCrystalCity) -> i128 {
    city.quarters
        .iter()
        .map(|q| i128::from(q.households_cents))
        .sum()
}

fn total_merchants(city: &TimeCrystalCity) -> i128 {
    city.quarters
        .iter()
        .map(|q| i128::from(q.merchants_cents))
        .sum()
}

fn total_food(city: &TimeCrystalCity) -> i128 {
    city.quarters.iter().map(|q| i128::from(q.food_stock)).sum()
}

fn total_shortages(city: &TimeCrystalCity) -> u64 {
    city.quarters.iter().map(|q| u64::from(q.shortages)).sum()
}

#[test]
fn struct_sizes_preserved_80b_and_32b() {
    assert_eq!(std::mem::size_of::<TimeCrystalQuarter>(), 80);
    assert_eq!(std::mem::size_of::<LedgerEntry>(), 32);
}

#[test]
fn arc_cow_checkpoints_and_forks_are_bit_exact_and_independent() {
    let city = TimeCrystalCity::metropolis(16, 2_000);
    let mut tl = TimeCrystalTimeline::new(city);
    let cp0_quarters = tl.city().quarters.clone();
    let cp0_hash = tl.checksum();
    let cp0_ledger_hash = tl.audit_ledger().checksum();

    let sched = EventSchedule::from_events(&[
        RareEvent {
            day: 4,
            kind: RareEventKind::Birth,
        },
        RareEvent {
            day: 9,
            kind: RareEventKind::MajorCrash,
        },
        RareEvent {
            day: 14,
            kind: RareEventKind::Shortage { units: 30 },
        },
        RareEvent {
            day: 20,
            kind: RareEventKind::MigrationIn { people: 5 },
        },
        RareEvent {
            day: 27,
            kind: RareEventKind::MigrationOut { people: 2 },
        },
    ]);

    tl.step_days(10, &sched);
    let cp1 = tl.checkpoint();
    assert_eq!(cp1, 1);
    let cp1_quarters = tl.city().quarters.clone();
    let cp1_hash = tl.checksum();
    let cp1_ledger_hash = tl.audit_ledger().checksum();

    tl.apply_shock(CounterfactualShock::WageDelta {
        quarter_mod: 2,
        delta_cents: 12_000,
    });
    tl.step_days(12, &sched);
    let cp2 = tl.checkpoint();
    assert_eq!(cp2, 2);
    let cp2_quarters = tl.city().quarters.clone();
    let cp2_hash = tl.checksum();
    let cp2_ledger_hash = tl.audit_ledger().checksum();

    // Fork at every checkpoint plus clone the live timeline (all share CoW Arc history).
    let mut fork0 = tl.fork_at_checkpoint(0).expect("cp0 must exist");
    let mut fork1 = tl.fork_at_checkpoint(cp1).expect("cp1 must exist");
    let mut fork2 = tl.fork_at_checkpoint(cp2).expect("cp2 must exist");
    let mut cloned = tl.clone();

    assert_eq!(fork0.city().quarters, cp0_quarters);
    assert_eq!(fork0.checksum(), cp0_hash);
    assert_eq!(fork0.audit_ledger().checksum(), cp0_ledger_hash);
    assert_eq!(fork0.checkpoint_count(), 1);

    assert_eq!(fork1.city().quarters, cp1_quarters);
    assert_eq!(fork1.checksum(), cp1_hash);
    assert_eq!(fork1.audit_ledger().checksum(), cp1_ledger_hash);
    assert_eq!(fork1.checkpoint_count(), 2);

    assert_eq!(fork2.city().quarters, cp2_quarters);
    assert_eq!(fork2.checksum(), cp2_hash);
    assert_eq!(fork2.audit_ledger().checksum(), cp2_ledger_hash);
    assert_eq!(fork2.checkpoint_count(), 3);

    assert_eq!(cloned.checksum(), cp2_hash);

    // Mutate every fork and the clone independently; parent and checkpoints must remain untouched.
    fork0.apply_shock(CounterfactualShock::FoodProductionDelta {
        quarter_mod: 0,
        delta_units: -250,
    });
    fork0.step_days(30, &sched);

    fork1.apply_shock(CounterfactualShock::CitywideRationShock { units_lost: 5_000 });
    fork1.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: 250_000,
    });
    fork1.step_days(15, &sched);

    fork2.apply_shock(CounterfactualShock::RentDelta {
        quarter_mod: 0,
        delta_cents: -15_000,
    });
    fork2.step_days(20, &sched);

    cloned.apply_shock(CounterfactualShock::TreasuryStimulus {
        per_quarter_cents: -100_000,
    });
    cloned.step_days(5, &sched);

    assert_eq!(tl.checksum(), cp2_hash, "mutating forks must not alter parent");
    assert_eq!(tl.city().quarters, cp2_quarters);
    assert_eq!(tl.city().total_delta_cents(), 0);
    assert_eq!(fork0.city().total_delta_cents(), 0);
    assert_eq!(fork1.city().total_delta_cents(), 0);
    assert_eq!(fork2.city().total_delta_cents(), 0);
    assert_eq!(cloned.city().total_delta_cents(), 0);
    assert_ne!(fork0.checksum(), cp2_hash);
    assert_ne!(fork1.checksum(), cp2_hash);
    assert_ne!(fork2.checksum(), cp2_hash);
    assert_ne!(cloned.checksum(), cp2_hash);

    let fork2_post_hash = fork2.checksum();
    assert_eq!(fork2.city().quarters[0].day, 42);

    // Rewinding fork1 restores bit-exact cp1 and cp0 without perturbing fork2 or parent.
    assert!(fork1.rewind_to_checkpoint(cp1));
    assert_eq!(fork1.city().quarters, cp1_quarters);
    assert_eq!(fork1.checksum(), cp1_hash);
    assert_eq!(fork1.audit_ledger().checksum(), cp1_ledger_hash);

    assert!(fork1.rewind_to_checkpoint(0));
    assert_eq!(fork1.city().quarters, cp0_quarters);
    assert_eq!(fork1.checksum(), cp0_hash);
    assert_eq!(fork1.audit_ledger().checksum(), cp0_ledger_hash);

    // Rewinding parent restores cp1 and cp0 bit-for-bit while fork2 remains untouched.
    assert!(tl.rewind_to_checkpoint(cp1));
    assert_eq!(tl.checkpoint_count(), 2);
    assert_eq!(tl.city().quarters, cp1_quarters);
    assert_eq!(tl.checksum(), cp1_hash);
    assert_eq!(tl.audit_ledger().checksum(), cp1_ledger_hash);
    assert!(tl.fork_at_checkpoint(cp2).is_none());

    assert!(tl.rewind_to_checkpoint(0));
    assert_eq!(tl.checkpoint_count(), 1);
    assert_eq!(tl.city().quarters, cp0_quarters);
    assert_eq!(tl.checksum(), cp0_hash);
    assert_eq!(tl.audit_ledger().checksum(), cp0_ledger_hash);

    assert_eq!(fork2.checksum(), fork2_post_hash);
    assert_eq!(fork2.city().quarters[0].day, 42);
}

#[test]
fn evaluate_policy_batch_matches_counterfactual_and_pareto_frontier() {
    let city = TimeCrystalCity::metropolis(8, 2_000);
    let timeline = TimeCrystalTimeline::new(city);
    let pre_hash = timeline.checksum();

    let sched = EventSchedule::from_events(&[
        RareEvent {
            day: 4,
            kind: RareEventKind::Birth,
        },
        RareEvent {
            day: 9,
            kind: RareEventKind::Shortage { units: 120 },
        },
        RareEvent {
            day: 15,
            kind: RareEventKind::MajorCrash,
        },
        RareEvent {
            day: 21,
            kind: RareEventKind::MigrationIn { people: 10 },
        },
        RareEvent {
            day: 26,
            kind: RareEventKind::Shortage { units: 80 },
        },
    ]);

    let s_baseline: [CounterfactualShock; 0] = [];
    let s_ration_cut = [CounterfactualShock::CitywideRationShock { units_lost: 4_000 }];
    let s_austerity_ration = [
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: -20_000,
        },
        CounterfactualShock::CitywideRationShock { units_lost: 4_000 },
    ];
    let s_stim_and_food = [
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 1_000_000,
        },
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 20_000,
        },
        CounterfactualShock::FoodProductionDelta {
            quarter_mod: 0,
            delta_units: 100,
        },
    ];
    let s_max_cash = [
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 5_000_000,
        },
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 40_000,
        },
    ];
    let s_max_food = [CounterfactualShock::FoodProductionDelta {
        quarter_mod: 0,
        delta_units: 400,
    }];

    let candidates = [
        PolicyCandidate {
            name: "baseline_hold",
            shocks: &s_baseline,
        },
        PolicyCandidate {
            name: "ration_cut_only",
            shocks: &s_ration_cut,
        },
        PolicyCandidate {
            name: "austerity_ration_cut",
            shocks: &s_austerity_ration,
        },
        PolicyCandidate {
            name: "stimulus_and_food_boost",
            shocks: &s_stim_and_food,
        },
        PolicyCandidate {
            name: "max_cash_stimulus",
            shocks: &s_max_cash,
        },
        PolicyCandidate {
            name: "max_food_reserve",
            shocks: &s_max_food,
        },
    ];

    let outcomes: Vec<PolicyOutcome> = timeline.evaluate_policy_batch(30, &sched, &candidates);
    assert_eq!(timeline.checksum(), pre_hash, "batch evaluation must not mutate timeline");
    assert_eq!(outcomes.len(), 6);

    // Every single candidate must match individual simulate_counterfactual bit-for-bit
    // and strictly conserve total cash (drift == 0).
    for (cand, out) in candidates.iter().zip(&outcomes) {
        let (_base_end, fork_end, expected_diff) =
            timeline.simulate_counterfactual(30, &sched, cand.shocks);
        assert_eq!(out.name, cand.name);
        assert_eq!(out.diff, expected_diff, "diff mismatch for {}", cand.name);
        assert!(out.diff.is_cash_conserved(), "cash drift for {}", cand.name);
        assert_eq!(out.diff.baseline_cash_drift, 0);
        assert_eq!(out.diff.fork_cash_drift, 0);
        assert_eq!(out.final_population, fork_end.total_population());
        assert_eq!(out.final_shortages, total_shortages(&fork_end));
        assert_eq!(out.final_households_cents, total_households(&fork_end));
        assert_eq!(out.final_food_stock, total_food(&fork_end));
    }

    // Exact Pareto frontier check:
    // - baseline_hold, ration_cut_only, austerity_ration_cut are strictly dominated.
    // - stimulus_and_food_boost (compromise), max_cash_stimulus (cash max), and
    //   max_food_reserve (food max) form the 3-policy Pareto frontier.
    assert!(!outcomes[0].pareto_optimal, "baseline_hold is dominated by stimulus_and_food_boost");
    assert!(!outcomes[1].pareto_optimal, "ration_cut_only is strictly dominated");
    assert!(!outcomes[2].pareto_optimal, "austerity_ration_cut is strictly dominated");
    assert!(outcomes[3].pareto_optimal, "stimulus_and_food_boost must be Pareto-optimal");
    assert!(outcomes[4].pareto_optimal, "max_cash_stimulus must be Pareto-optimal");
    assert!(outcomes[5].pareto_optimal, "max_food_reserve must be Pareto-optimal");

    // Edge cases: empty candidates, single candidate, and identical tied policies.
    assert!(timeline.evaluate_policy_batch(30, &sched, &[]).is_empty());
    let single = timeline.evaluate_policy_batch(30, &sched, &candidates[1..2]);
    assert_eq!(single.len(), 1);
    assert!(single[0].pareto_optimal);

    let tied = [
        PolicyCandidate {
            name: "tie_a",
            shocks: &s_stim_and_food,
        },
        PolicyCandidate {
            name: "tie_b",
            shocks: &s_stim_and_food,
        },
        PolicyCandidate {
            name: "dominated",
            shocks: &s_ration_cut,
        },
    ];
    let tied_outcomes = timeline.evaluate_policy_batch(30, &sched, &tied);
    assert!(tied_outcomes[0].pareto_optimal);
    assert!(tied_outcomes[1].pareto_optimal);
    assert!(!tied_outcomes[2].pareto_optimal);

    // Parallel-threshold batch parity (256 quarters x ~300 event days x 5 runs >= 64k work).
    let par_city = TimeCrystalCity::metropolis(256, 1_500);
    let par_tl = TimeCrystalTimeline::new(par_city);
    let par_sched = make_deterministic_schedule(1_500, 300);
    let par_candidates = &candidates[1..5];
    let par_outcomes = par_tl.evaluate_policy_batch(300, &par_sched, par_candidates);
    assert_eq!(par_outcomes.len(), par_candidates.len());
    for (cand, out) in par_candidates.iter().zip(&par_outcomes) {
        let (_b, fork_end, expected_diff) =
            par_tl.simulate_counterfactual(300, &par_sched, cand.shocks);
        assert_eq!(out.diff, expected_diff, "parallel batch mismatch for {}", cand.name);
        assert!(out.diff.is_cash_conserved());
        assert_eq!(out.final_population, fork_end.total_population());
        assert_eq!(out.final_shortages, total_shortages(&fork_end));
        assert_eq!(out.final_households_cents, total_households(&fork_end));
        assert_eq!(out.final_food_stock, total_food(&fork_end));
    }
}

#[test]
fn shock_sensitivity_gradient_finite_differences_and_conservation() {
    let city = TimeCrystalCity::metropolis(6, 1_500);
    let timeline = TimeCrystalTimeline::new(city);
    let pre_hash = timeline.checksum();
    let sched = make_deterministic_schedule(120, 30);

    let sens: ShockSensitivity = timeline.shock_sensitivity_gradient(30, &sched, 250_000, 1_000);
    assert_eq!(timeline.checksum(), pre_hash);
    assert!(sens.is_cash_conserved());
    assert_eq!(sens.cash_drift, 0);
    assert_eq!(sens.stimulus_step_cents, 250_000);
    assert_eq!(sens.wage_step_cents, 1_000);
    assert_eq!(sens.stimulus_delta_households_cents, 6 * 250_000);
    assert_eq!(sens.stimulus_delta_merchants_cents, -(6 * 250_000));
    assert_eq!(sens.stimulus_delta_food_stock, 0);
    assert_eq!(sens.stimulus_delta_shortages, 0);
    assert_eq!(sens.wage_delta_households_cents, 6 * 30 * 1_000);
    assert_eq!(sens.wage_delta_merchants_cents, -(6 * 30 * 1_000));
    assert_eq!(sens.wage_delta_food_stock, 0);
    assert_eq!(sens.wage_delta_shortages, 0);

    // Exact match against individual simulate_counterfactual calls.
    let (_, _, stim_ref) = timeline.simulate_counterfactual(
        30,
        &sched,
        &[CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 250_000,
        }],
    );
    let (_, _, wage_ref) = timeline.simulate_counterfactual(
        30,
        &sched,
        &[CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: 1_000,
        }],
    );
    assert_eq!(sens.stimulus_delta_households_cents, stim_ref.delta_households_cents);
    assert_eq!(sens.stimulus_delta_merchants_cents, stim_ref.delta_merchants_cents);
    assert_eq!(sens.wage_delta_households_cents, wage_ref.delta_households_cents);
    assert_eq!(sens.wage_delta_merchants_cents, wage_ref.delta_merchants_cents);

    // Negative perturbations and extreme i64::MAX / i64::MIN bounds preserve cash_drift == 0.
    let neg = timeline.shock_sensitivity_gradient(30, &sched, -100_000, -500);
    assert!(neg.is_cash_conserved());
    assert_eq!(neg.stimulus_delta_households_cents, -600_000);
    assert_eq!(neg.stimulus_delta_merchants_cents, 600_000);
    assert_eq!(neg.wage_delta_households_cents, -90_000);
    assert_eq!(neg.wage_delta_merchants_cents, 90_000);

    let extreme = timeline.shock_sensitivity_gradient(30, &sched, i64::MAX, i64::MIN);
    assert!(extreme.is_cash_conserved());
    assert_eq!(
        extreme.stimulus_delta_households_cents + extreme.stimulus_delta_merchants_cents,
        0
    );
    assert_eq!(
        extreme.wage_delta_households_cents + extreme.wage_delta_merchants_cents,
        0
    );

    // Empty city never panics and reports zero deltas with zero drift.
    let empty_tl = TimeCrystalTimeline::new(TimeCrystalCity::default());
    let empty_sens = empty_tl.shock_sensitivity_gradient(30, &sched, 50_000, 1_000);
    assert!(empty_sens.is_cash_conserved());
    assert_eq!(empty_sens.stimulus_delta_households_cents, 0);
    assert_eq!(empty_sens.wage_delta_households_cents, 0);
}

#[test]
fn fast_forward_elastic_zero_sum_and_shortage_surplus_divergence() {
    // 1. Zero elasticity matches rigid step_days bit-for-bit.
    let base = TimeCrystalCity::metropolis(6, 2_000);
    let mut rigid = base.clone();
    let mut elastic_zero = base.clone();
    rigid.step_days(45, &[]);
    elastic_zero.fast_forward_elastic(45, 0, 0);
    assert_eq!(elastic_zero.quarters, rigid.quarters);
    assert_eq!(elastic_zero.total_delta_cents(), 0);

    // 2. Scarcity / shortage regime: dampens effective rent drain & raises merchant cash pressure.
    let scarcity_city = TimeCrystalCity {
        quarters: (0..4)
            .map(|i| {
                TimeCrystalQuarter::new(
                    i,
                    2_000,      // eats 400/day, weekly_need = 2,800
                    1_600,      // 4 days of stock (below weekly_need)
                    250,        // net deficit -150/day
                    200_000,    // daily wages
                    240_000,    // daily rent (net drain -40,000/day in rigid mode)
                    20_000_000, // households
                    50_000_000, // merchants
                )
            })
            .collect(),
    };
    let mut rigid_scarcity = scarcity_city.clone();
    let mut elastic_scarcity = scarcity_city.clone();
    rigid_scarcity.step_days(60, &[]);
    elastic_scarcity.fast_forward_elastic(60, 2_500, 1_500);

    assert_eq!(rigid_scarcity.total_delta_cents(), 0);
    assert_eq!(elastic_scarcity.total_delta_cents(), 0);
    assert!(elastic_scarcity.quarters.iter().all(|q| q.delta_cents() == 0));
    assert!(total_shortages(&elastic_scarcity) > 0);
    assert_eq!(
        total_shortages(&elastic_scarcity),
        total_shortages(&rigid_scarcity),
        "physical food shortages match while cash flows adjust elastically"
    );
    let scarcity_hh_gain = total_households(&elastic_scarcity) - total_households(&rigid_scarcity);
    let scarcity_merch_delta =
        total_merchants(&elastic_scarcity) - total_merchants(&rigid_scarcity);
    assert!(
        scarcity_hh_gain > 0,
        "scarcity rent relief must retain household cash vs rigid fast_forward (gain={scarcity_hh_gain})"
    );
    assert!(
        scarcity_merch_delta < 0,
        "scarcity must raise merchant cash pressure (delta={scarcity_merch_delta})"
    );
    assert_eq!(
        scarcity_hh_gain + scarcity_merch_delta,
        0,
        "elastic scarcity divergence must be strictly zero-sum"
    );

    // 3. Epoch additivity: 28 days == 4 x 7-day elastic epochs bit-for-bit.
    let mut bulk_28 = scarcity_city.clone();
    let mut stepped_4x7 = scarcity_city;
    bulk_28.fast_forward_elastic(28, 2_500, 1_500);
    for _ in 0..4 {
        stepped_4x7.fast_forward_elastic(7, 2_500, 1_500);
    }
    assert_eq!(bulk_28.quarters, stepped_4x7.quarters);
    assert_eq!(bulk_28.total_delta_cents(), 0);

    // 4. Surplus regime: boosts household wages strictly zero-sum.
    let mut rigid_surplus = base.clone();
    let mut elastic_surplus = base.clone();
    let mut elastic_relief_only = base;
    rigid_surplus.step_days(60, &[]);
    elastic_surplus.fast_forward_elastic(60, 2_500, 1_500);
    elastic_relief_only.fast_forward_elastic(60, 2_500, 0);

    assert_eq!(elastic_surplus.total_delta_cents(), 0);
    assert_eq!(
        elastic_relief_only.quarters, rigid_surplus.quarters,
        "healthy surplus city with 0 wage bonus must match rigid fast_forward bit-for-bit"
    );
    let surplus_hh_gain = total_households(&elastic_surplus) - total_households(&rigid_surplus);
    let surplus_merch_delta = total_merchants(&elastic_surplus) - total_merchants(&rigid_surplus);
    assert!(
        surplus_hh_gain > 0,
        "surplus wage bonus must boost household cash vs rigid fast_forward"
    );
    assert_eq!(
        surplus_hh_gain + surplus_merch_delta,
        0,
        "elastic surplus wage boost must be strictly zero-sum"
    );

    // 5. Boundary & saturation safety (empty, days=0, day=u32::MAX, extreme bps & balances).
    let mut empty = TimeCrystalCity::default();
    empty.fast_forward_elastic(30, 5_000, 5_000);
    assert!(empty.quarters.is_empty());

    let mut maxed = TimeCrystalQuarter::new(0, 1_000, 0, 0, 50_000, 40_000, 100_000, 100_000);
    maxed.day = u32::MAX;
    let maxed_before = maxed;
    maxed.fast_forward_elastic(100, u16::MAX, u16::MAX);
    assert_eq!(maxed, maxed_before);

    let mut extreme = TimeCrystalCity {
        quarters: vec![
            TimeCrystalQuarter::new(0, 2_000, 0, 0, 500_000, 200_000, i64::MAX - 5, 1_000_000),
            TimeCrystalQuarter::new(1, 2_000, 20_000, 900, 500_000, 100_000, i64::MIN + 50, i64::MAX),
        ],
    };
    extreme.fast_forward_elastic(90, u16::MAX, u16::MAX);
    assert_eq!(extreme.total_delta_cents(), 0);
}

#[test]
fn causal_ledger_forensic_queries_and_prefix_fork_at() {
    let mut ledger = CausalLedger::new(vec![100_i64; 96]);

    // Mix low slots (< 64) and high slots (>= 64), repeated slots, and negative/positive deltas.
    assert!(ledger.apply(10, 0, 1, 150)); // tick 1: +50
    assert!(ledger.apply(10, 3, 1, 80)); // tick 2: -20
    assert!(ledger.apply(20, 0, 2, 210)); // tick 3: +60
    assert!(ledger.apply(20, 70, 2, 500)); // tick 4: +400
    assert!(ledger.apply(30, 70, 3, 450)); // tick 5: -50
    assert!(ledger.apply(10, 95, 1, 0)); // tick 6: -100
    assert!(ledger.apply(30, 63, 3, 125)); // tick 7: +25 (low boundary)
    assert!(ledger.apply(30, 64, 3, 175)); // tick 8: +75 (high boundary)

    let pre_hash = ledger.checksum();

    // entries_for_cause
    let c10: Vec<u32> = ledger.entries_for_cause(10).map(|e| e.tick).collect();
    let c20: Vec<u32> = ledger.entries_for_cause(20).map(|e| e.tick).collect();
    let c30: Vec<u32> = ledger.entries_for_cause(30).map(|e| e.tick).collect();
    assert_eq!(c10, vec![1, 2, 6]);
    assert_eq!(c20, vec![3, 4]);
    assert_eq!(c30, vec![5, 7, 8]);
    assert_eq!(ledger.entries_for_cause(999).count(), 0);

    // entries_for_slot
    let s0: Vec<(u32, i64, i64)> = ledger
        .entries_for_slot(0)
        .map(|e| (e.tick, e.before, e.after))
        .collect();
    let s70: Vec<(u32, i64, i64)> = ledger
        .entries_for_slot(70)
        .map(|e| (e.tick, e.before, e.after))
        .collect();
    assert_eq!(s0, vec![(1, 100, 150), (3, 150, 210)]);
    assert_eq!(s70, vec![(4, 100, 500), (5, 500, 450)]);
    assert_eq!(ledger.entries_for_slot(999).count(), 0);

    // diff_ticks across full span, mid span, low-only span, empty/inverted spans, and past tip.
    assert_eq!(
        ledger.diff_ticks(0, 8),
        LedgerTickDiff {
            from_tick: 0,
            to_tick: 8,
            entry_count: 8,
            distinct_slots: 6,
            net_delta: 440,
        }
    );
    assert_eq!(
        ledger.diff_ticks(2, 6),
        LedgerTickDiff {
            from_tick: 2,
            to_tick: 6,
            entry_count: 4,
            distinct_slots: 3,
            net_delta: 310,
        }
    );
    assert_eq!(
        ledger.diff_ticks(0, 3),
        LedgerTickDiff {
            from_tick: 0,
            to_tick: 3,
            entry_count: 3,
            distinct_slots: 2,
            net_delta: 90,
        }
    );
    assert_eq!(
        ledger.diff_ticks(5, 5),
        LedgerTickDiff {
            from_tick: 5,
            to_tick: 5,
            entry_count: 0,
            distinct_slots: 0,
            net_delta: 0,
        }
    );
    assert_eq!(
        ledger.diff_ticks(7, 2),
        LedgerTickDiff {
            from_tick: 7,
            to_tick: 2,
            entry_count: 0,
            distinct_slots: 0,
            net_delta: 0,
        }
    );
    assert_eq!(
        ledger.diff_ticks(6, u32::MAX),
        LedgerTickDiff {
            from_tick: 6,
            to_tick: u32::MAX,
            entry_count: 2,
            distinct_slots: 2,
            net_delta: 100,
        }
    );
    assert_eq!(ledger.checksum(), pre_hash, "forensic queries must not mutate ledger");

    // Prefix fork_at must match clone + rewind_to bit-for-bit across all tick boundaries.
    for target_tick in [0, 1, 2, 3, 5, 7, 8, 999, u32::MAX] {
        let fork = ledger.fork_at(target_tick);
        let mut expected = ledger.clone();
        expected.rewind_to(target_tick);

        assert_eq!(fork.tick(), expected.tick(), "tick mismatch at {target_tick}");
        assert_eq!(fork.state(), expected.state(), "state mismatch at {target_tick}");
        assert_eq!(fork.log(), expected.log(), "log mismatch at {target_tick}");
        assert_eq!(fork.checksum(), expected.checksum(), "checksum mismatch at {target_tick}");
        assert_eq!(fork.log().len(), (target_tick as usize).min(8));

        let state_sum: i128 = fork.state().iter().map(|&v| i128::from(v)).sum();
        assert_eq!(
            state_sum - 9_600,
            ledger.diff_ticks(0, target_tick).net_delta,
            "telescoping net_delta must match fork state sum at {target_tick}"
        );
    }

    // Diverging a forked ledger must not mutate the source ledger.
    let mut branch = ledger.fork_at(3);
    assert!(branch.apply(77, 1, 9, -999));
    assert_eq!(branch.tick(), 4);
    assert_eq!(branch.state()[1], -999);
    assert_eq!(ledger.checksum(), pre_hash);
    assert_eq!(ledger.state()[1], 100);
}
