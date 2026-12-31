// SPDX-License-Identifier: GPL-3.0-only
//! External adversarial integration harness for `foreplay-verifier::eris_society_verifier`
//! and the 28-symbol `foreplay-eris::society::cartridge` C-ABI v3.1 surface.

use std::mem::{align_of, size_of};
use std::ptr;

use foreplay_audio::CrowdMoodHistogram;
use foreplay_persona::society_face_bridge::{SocietyCrowdProfile, acoustic_profile_to_crowd_mood};
use foreplay_player::foreplay_eris::society::cartridge::{
    ERIS_ERR_INVALID_EDGES, ERIS_ERR_INVALID_TOWN, ERIS_ERR_INVALID_VALUE, ERIS_ERR_NULL,
    ERIS_ERR_OOB_EDGE, ERIS_OK, ErisCityCartridge, ErisForecastResult, MAX_CARTRIDGE_EDGES,
    MAX_FORECAST_QUARTERS, eris_cartridge_barge_in_count, eris_cartridge_checksum,
    eris_cartridge_checksum_v2, eris_cartridge_create_v2, eris_cartridge_dual_culture_for_town,
    eris_cartridge_free, eris_cartridge_ledger_delta_cents, eris_cartridge_new,
    eris_cartridge_report_crash_v2, eris_cartridge_report_road_block,
    eris_cartridge_report_supply_shortage, eris_cartridge_step_hour, eris_cartridge_step_hour_v2,
    eris_cartridge_step_seconds, eris_cartridge_town_ambient_db, eris_dual_culture_eval_traits,
    eris_time_crystal_forecast,
};
use foreplay_player::foreplay_eris::society::{
    CounterfactualShock, CrowdAcousticProfile, DUAL_CULTURE_LANES, RareEvent, RareEventKind,
};
use foreplay_player::society_runtime::profile_to_crowd_histogram;
use foreplay_verifier::eris_society_verifier::{
    CAbiFuzzCase, CausalLedgerOp, ERIS_C_ABI_V3_1_SYMBOL_COUNT, QuarterOracleInput,
    check_c_abi_v3_1_fuzz_case, check_causal_ledger_sequence, check_extreme_shock_conservation,
    check_quarter_semigroup_and_conservation, check_three_way_acoustic_parity,
    run_eris_society_verification_report, run_eris_society_verification_suite,
    verify_c_abi_v3_1_hostile_boundary_oracle, verify_causal_ledger_rewind_fork_oracle,
    verify_convergence_bridge_and_scorecards_oracle, verify_three_way_acoustic_differential_oracle,
    verify_zero_sum_conservation_oracle,
};
use proptest::prelude::*;

#[repr(align(8))]
struct Guard128([u8; 128]);

#[test]
fn public_eris_society_verification_suite_and_report_pass() {
    let report = run_eris_society_verification_report();
    assert_eq!(report.c_abi_symbols_exercised, ERIS_C_ABI_V3_1_SYMBOL_COUNT);
    assert!(report.total_cases > 0);
    assert!(
        report.conservation.passed,
        "conservation failed: {}",
        report.conservation.detail
    );
    assert!(
        report.causal_ledger.passed,
        "causal_ledger failed: {}",
        report.causal_ledger.detail
    );
    assert!(
        report.acoustic_differential.passed,
        "acoustic_differential failed: {}",
        report.acoustic_differential.detail
    );
    assert!(
        report.c_abi_v3_1_hostile.passed,
        "c_abi_v3_1_hostile failed: {}",
        report.c_abi_v3_1_hostile.detail
    );
    assert!(
        report.convergence_and_scorecard.passed,
        "convergence_and_scorecard failed: {}",
        report.convergence_and_scorecard.detail
    );
    assert!(report.all_invariants_held);

    let receipt = run_eris_society_verification_suite();
    assert_eq!(receipt, report.into_receipt());
    assert!(receipt.invariants_held);
    assert!(receipt.cases_executed > 0);
}

#[test]
fn individual_eris_society_oracles_all_hold() {
    for check in [
        verify_zero_sum_conservation_oracle(),
        verify_causal_ledger_rewind_fork_oracle(),
        verify_three_way_acoustic_differential_oracle(),
        verify_c_abi_v3_1_hostile_boundary_oracle(),
        verify_convergence_bridge_and_scorecards_oracle(),
    ] {
        assert!(check.cases_executed > 0, "{} ran 0 cases", check.name);
        assert!(check.passed, "{} failed: {}", check.name, check.detail);
    }
}

#[test]
fn adversarial_extreme_i64_conservation_and_semigroup_splits() {
    let events = [
        RareEvent {
            day: 1,
            kind: RareEventKind::Shortage { units: 500 },
        },
        RareEvent {
            day: 7,
            kind: RareEventKind::MigrationIn { people: 250 },
        },
        RareEvent {
            day: 19,
            kind: RareEventKind::MigrationOut { people: 400 },
        },
        RareEvent {
            day: 19,
            kind: RareEventKind::MajorCrash,
        },
    ];
    let input = QuarterOracleInput {
        town: 3,
        population: 20_000,
        food_stock: 3_500,
        daily_food_produced: 2_200,
        daily_wages_cents: i64::MAX / 2,
        daily_rent_cents: i64::MIN / 2,
        households_cents: i64::MAX - 10_000,
        merchants_cents: i64::MAX - 5_000,
        days_a: 13,
        days_b: 47,
        relief_bps: u16::MAX,
        bonus_bps: u16::MAX,
    };
    check_quarter_semigroup_and_conservation(&input, &events)
        .expect("quarter semigroup and i128 conservation");

    let extreme_shocks = [
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: i64::MAX,
        },
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: i64::MIN,
        },
        CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: i64::MAX,
        },
        CounterfactualShock::RentDelta {
            quarter_mod: 0,
            delta_cents: i64::MAX,
        },
        CounterfactualShock::CitywideRationShock {
            units_lost: u32::MAX,
        },
    ];
    check_extreme_shock_conservation(10, 400, 90, &extreme_shocks, 10_000, 10_000)
        .expect("extreme i64 counterfactual shock conservation");
}

#[test]
fn adversarial_causal_ledger_high_slots_rewind_fork_and_telescoping() {
    let mut initial = vec![10_i64; 80];
    initial[0] = i64::MAX / 4;
    initial[63] = i64::MIN / 4;
    initial[64] = 9_999;
    initial[79] = -9_999;

    let ops = [
        CausalLedgerOp::Apply {
            cause_id: 1,
            slot: 0,
            kind: 1,
            after: 0,
        },
        CausalLedgerOp::Apply {
            cause_id: 2,
            slot: 64,
            kind: 2,
            after: -50_000,
        },
        CausalLedgerOp::Apply {
            cause_id: 1,
            slot: 79,
            kind: 3,
            after: 123_456,
        },
        CausalLedgerOp::Apply {
            cause_id: 3,
            slot: 200,
            kind: 4,
            after: 999,
        },
        CausalLedgerOp::DiffCheck {
            from_tick: 0,
            mid_tick: 2,
            to_tick: 3,
        },
        CausalLedgerOp::ForkAndMutate {
            target_tick: 1,
            cause_id: 9,
            slot: 64,
            kind: 8,
            after: 42,
        },
        CausalLedgerOp::Rewind { target_tick: 1 },
        CausalLedgerOp::Apply {
            cause_id: 4,
            slot: 63,
            kind: 5,
            after: 500,
        },
        CausalLedgerOp::DiffCheck {
            from_tick: 0,
            mid_tick: 1,
            to_tick: 2,
        },
    ];
    check_causal_ledger_sequence(initial, &ops).expect("causal ledger high-slot oracle");
}

#[test]
fn adversarial_three_way_acoustic_hostile_floats_exact_parity() {
    let hostile = CrowdAcousticProfile {
        total_people: 12_345,
        happy: f32::NAN,
        angry: f32::INFINITY,
        panic: f32::NEG_INFINITY,
        mourn: -0.0,
        density: 99.0,
        distance_m: f32::NEG_INFINITY,
        ambient_db_spl: f32::NAN,
    };
    check_three_way_acoustic_parity(hostile).expect("three-way hostile acoustic parity");

    let audio_hist: CrowdMoodHistogram = profile_to_crowd_histogram(hostile);
    let persona_prof = SocietyCrowdProfile {
        total_people: hostile.total_people,
        happy: hostile.happy,
        angry: hostile.angry,
        panic: hostile.panic,
        mourn: hostile.mourn,
        density: hostile.density,
        distance_m: hostile.distance_m,
        ambient_db_spl: hostile.ambient_db_spl,
    };
    let persona_mood = acoustic_profile_to_crowd_mood(&persona_prof);
    assert_eq!(audio_hist.happy.to_bits(), 0.0_f32.to_bits());
    assert_eq!(audio_hist.angry.to_bits(), 0.0_f32.to_bits());
    assert_eq!(audio_hist.panic.to_bits(), 0.0_f32.to_bits());
    assert_eq!(audio_hist.mourn.to_bits(), 0.0_f32.to_bits());
    assert_eq!(audio_hist.density.to_bits(), 1.0_f32.to_bits());
    assert_eq!(audio_hist.distance_m.to_bits(), 2_000.0_f32.to_bits());
    assert_eq!(audio_hist.happy.to_bits(), persona_mood.happy.to_bits());
    assert_eq!(audio_hist.angry.to_bits(), persona_mood.angry.to_bits());
    assert_eq!(audio_hist.panic.to_bits(), persona_mood.panic.to_bits());
    assert_eq!(audio_hist.mourn.to_bits(), persona_mood.mourn.to_bits());
}

#[test]
fn adversarial_c_abi_v3_1_hostile_boundary_unaligned_and_mixed_step_harness() {
    // 1. Edge-count and forecast-quarter rejection bounds.
    assert!(eris_cartridge_new(0, 2, 0, 0, 0, 0).is_null());
    assert!(eris_cartridge_new(MAX_CARTRIDGE_EDGES + 1, 2, 0, 0, 0, 0).is_null());

    let mut bad_ptr: *mut ErisCityCartridge = ptr::dangling_mut();
    let mut forecast_out = ErisForecastResult::default();
    // SAFETY: Stack locals are writable; C-ABI validates invalid bounds before allocation/write.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(0, 2, 0, 0, 0, 0, &mut bad_ptr),
            ERIS_ERR_INVALID_EDGES
        );
        assert!(bad_ptr.is_null());
        assert_eq!(
            eris_time_crystal_forecast(0, 100, 10, 0, 0, &mut forecast_out),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_time_crystal_forecast(MAX_FORECAST_QUARTERS + 1, 100, 10, 0, 0, &mut forecast_out),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_time_crystal_forecast(4, 100, 10, 0, 0, ptr::null_mut()),
            ERIS_ERR_NULL
        );
    }

    // 2. Mixed `step_seconds(1800.0)` + `step_hour_v2()` vs `step_hour()` + unaligned `0xA5` guard writes.
    let c_v1 = eris_cartridge_new(10, 3, 100_000, 50_000, 80_000, 300);
    assert!(!c_v1.is_null());
    let mut c_mixed: *mut ErisCityCartridge = ptr::null_mut();
    let mut guard_forecast = Guard128([0xA5_u8; 128]);
    let mut guard_dual = Guard128([0xA5_u8; 128]);

    // SAFETY: `c_v1` and `c_mixed` are uniquely owned in this test and freed before returning;
    // both `Guard128` buffers are 128-byte stack arrays with 8-byte aligned bases so offset 3
    // leaves 125 writable bytes strictly in bounds.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(10, 3, 100_000, 50_000, 80_000, 300, &mut c_mixed),
            ERIS_OK
        );

        // Hostile dt_seconds and OOB checks.
        for bad_dt in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0_f32,
            86_400.0 * 31.0 + 1.0,
        ] {
            assert_eq!(
                eris_cartridge_step_seconds(c_mixed, bad_dt),
                ERIS_ERR_INVALID_VALUE
            );
        }
        assert_eq!(
            eris_cartridge_report_crash_v2(c_mixed, 10, 1, 3, ptr::null_mut()),
            ERIS_ERR_OOB_EDGE
        );
        let mut dummy_db = 0.0_f32;
        assert_eq!(
            eris_cartridge_town_ambient_db(c_mixed, 3, 100, 10.0, &mut dummy_db),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(c_mixed, 0, 100, f32::NAN, &mut dummy_db),
            ERIS_ERR_INVALID_VALUE
        );

        // Seed identical incidents on both handles.
        for ptr_handle in [c_v1, c_mixed] {
            assert_eq!(
                eris_cartridge_report_crash_v2(ptr_handle, 1, 5, 4, ptr::null_mut()),
                ERIS_OK
            );
            assert_eq!(
                eris_cartridge_report_road_block(ptr_handle, 4, 3, ptr::null_mut()),
                ERIS_OK
            );
            assert_eq!(
                eris_cartridge_report_supply_shortage(ptr_handle, 1, 1, 50, ptr::null_mut()),
                ERIS_OK
            );
        }

        // Advance both handles by 2 exact simulated hours via different paths.
        assert_eq!(eris_cartridge_step_hour(c_v1), 1);
        assert_eq!(eris_cartridge_step_hour(c_v1), 1);

        assert_eq!(eris_cartridge_step_seconds(c_mixed, 0.0), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(c_mixed, -0.0), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(c_mixed, 1_800.0), ERIS_OK);
        assert_eq!(eris_cartridge_step_hour_v2(c_mixed), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(c_mixed, 1_800.0), ERIS_OK);

        let sum_v1 = eris_cartridge_checksum(c_v1);
        let mut sum_mixed = 0_u64;
        assert_eq!(eris_cartridge_checksum_v2(c_mixed, &mut sum_mixed), ERIS_OK);
        assert_eq!(sum_v1, sum_mixed);

        let mut delta = 99_i64;
        assert_eq!(
            eris_cartridge_ledger_delta_cents(c_mixed, &mut delta),
            ERIS_OK
        );
        assert_eq!(delta, 0);

        let mut barge = 0_u32;
        assert_eq!(
            eris_cartridge_barge_in_count(c_mixed, 1, &mut barge),
            ERIS_OK
        );
        assert!(barge >= 2);

        // Unaligned 0xA5 guard-byte write for DualCultureField and ErisForecastResult.
        let dual_dst = guard_dual.0.as_mut_ptr().add(3);
        let forecast_dst = guard_forecast.0.as_mut_ptr().add(3);
        assert_eq!((dual_dst as usize) % align_of::<f32>(), 3);
        assert_eq!(
            (forecast_dst as usize) % align_of::<ErisForecastResult>(),
            3
        );

        assert_eq!(
            eris_cartridge_dual_culture_for_town(c_mixed, 1, dual_dst.cast()),
            ERIS_OK
        );
        let trait_eval = eris_dual_culture_eval_traits(dual_dst.cast(), 40, 200, 150, 220);
        assert!(trait_eval.is_finite() && (-1.0..=1.0).contains(&trait_eval));

        assert_eq!(
            eris_time_crystal_forecast(8, 300, 30, i64::MAX, 600, forecast_dst.cast()),
            ERIS_OK
        );
        let res: ErisForecastResult = ptr::read_unaligned(forecast_dst.cast());
        assert_eq!(res.baseline_cash_drift_cents, 0);
        assert_eq!(res.fork_cash_drift_cents, 0);
        assert_eq!(
            i128::from(res.delta_households_cents) + i128::from(res.delta_merchants_cents),
            0
        );

        eris_cartridge_free(c_v1);
        eris_cartridge_free(c_mixed);
    }

    let dual_bytes = size_of::<[f32; DUAL_CULTURE_LANES]>();
    let forecast_bytes = size_of::<ErisForecastResult>();
    assert!(guard_dual.0[..3].iter().all(|&b| b == 0xA5));
    assert!(guard_dual.0[3 + dual_bytes..].iter().all(|&b| b == 0xA5));
    assert!(guard_forecast.0[..3].iter().all(|&b| b == 0xA5));
    assert!(
        guard_forecast.0[3 + forecast_bytes..]
            .iter()
            .all(|&b| b == 0xA5)
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::with_cases(32)
    })]

    #[test]
    fn integration_prop_c_abi_v3_1_fuzz_case_holds(
        edges in 1_u32..=16_u32,
        towns in 0_u16..=6_u16,
        crash_edge in 0_u32..=24_u32,
        severity in any::<u8>(),
        forecast_quarters in 1_u32..=4_u32,
        pop_per_quarter in 0_u32..=300_u32,
        forecast_days in 0_u32..=30_u32,
        stimulus_per_quarter_cents in prop_oneof![
            -500_000_i64..=500_000_i64,
            Just(i64::MAX),
            Just(i64::MIN),
        ],
        ration_loss_units in 0_u32..=2_000_u32,
        hostile_dt_seconds in prop_oneof![
            Just(f32::NAN),
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
            Just(-0.01_f32),
            Just(86_400.0 * 31.0 + 1.0),
        ],
    ) {
        let case = CAbiFuzzCase {
            edges,
            towns,
            crash_edge,
            severity,
            forecast_quarters,
            pop_per_quarter,
            forecast_days,
            stimulus_per_quarter_cents,
            ration_loss_units,
            hostile_dt_seconds,
        };
        let res = check_c_abi_v3_1_fuzz_case(&case);
        prop_assert!(res.is_ok(), "{res:?}");
    }
}
