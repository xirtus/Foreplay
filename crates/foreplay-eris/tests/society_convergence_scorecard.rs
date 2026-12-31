// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Strict RFC-8259 JSON, invariant bounds, non-finite float safety, and live
//! snapshot verification for [`ConvergenceScorecard`].

use foreplay_eris::society::{
    AcousticRing, ConvergenceScorecard, DriverState, DualCultureField, HostIncident, MemeKind,
    OutletKind, PersonaTraits, SimpleRoadGraph, SocietyState, SupplyLedger,
};
use std::hint::black_box;
use std::time::Instant;

fn is_valid_rfc8259_number(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    if bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return false;
        }
    }
    if bytes[i] == b'0' {
        i += 1;
    } else if bytes[i].is_ascii_digit() {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == bytes.len()
}

/// Validates and parses a flat RFC-8259 JSON object of booleans, `null`, and numbers.
fn parse_flat_json_object(json: &str) -> Vec<(String, String)> {
    assert!(
        json.starts_with('{') && json.ends_with('}'),
        "scorecard JSON must be an object: {json}"
    );
    assert!(
        !json.contains("NaN") && !json.contains("inf") && !json.contains("Inf"),
        "RFC-8259 forbids bare NaN/inf tokens: {json}"
    );
    let inner = &json[1..json.len() - 1];
    assert!(!inner.is_empty(), "scorecard JSON object must not be empty");
    assert!(
        !inner.ends_with(','),
        "RFC-8259 forbids trailing commas: {json}"
    );

    let mut pairs: Vec<(String, String)> = Vec::new();
    for entry in inner.split(',') {
        let (raw_key, raw_val) = entry
            .split_once(':')
            .expect("each JSON object member must contain ':'");
        assert!(
            raw_key.len() >= 2 && raw_key.starts_with('"') && raw_key.ends_with('"'),
            "JSON key must be double-quoted: {raw_key}"
        );
        let key = &raw_key[1..raw_key.len() - 1];
        assert!(
            !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
            "unexpected scorecard JSON key characters: {key}"
        );
        assert!(
            raw_val == "true"
                || raw_val == "false"
                || raw_val == "null"
                || is_valid_rfc8259_number(raw_val),
            "invalid RFC-8259 value for key `{key}`: `{raw_val}` in {json}"
        );
        assert!(
            !pairs.iter().any(|(k, _)| k == key),
            "duplicate JSON key `{key}` in {json}"
        );
        pairs.push((key.to_string(), raw_val.to_string()));
    }
    pairs
}

fn field_value<'a>(pairs: &'a [(String, String)], key: &str) -> &'a str {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .expect("expected ConvergenceScorecard JSON key must exist")
}

fn valid_baseline_scorecard() -> ConvergenceScorecard {
    ConvergenceScorecard {
        quarters: 4,
        total_people: 10_000,
        synced_cars: 256,
        town_ambient_db: 46.5,
        barge_in_count: 2,
        dual_culture_active_load: 0.25,
        counterfactual_cash_drift: 0,
        step_us_p99: 14.25,
        dual_eval_ns: 1.85,
        counterfactual_ms: 0.42,
    }
}

#[test]
fn convergence_scorecard_valid_metrics_pass_and_strict_json() {
    let card = valid_baseline_scorecard();
    let copy = card;
    assert_eq!(card, copy);
    assert!(!format!("{card:?}").is_empty());
    assert!(card.pass(), "baseline scorecard must pass: {}", card.to_json());

    let json = card.to_json();
    let pairs = parse_flat_json_object(&json);
    assert_eq!(pairs.len(), 11);
    assert_eq!(field_value(&pairs, "pass"), "true");
    assert_eq!(field_value(&pairs, "quarters"), "4");
    assert_eq!(field_value(&pairs, "total_people"), "10000");
    assert_eq!(field_value(&pairs, "synced_cars"), "256");
    assert_eq!(field_value(&pairs, "town_ambient_db"), "46.50");
    assert_eq!(field_value(&pairs, "barge_in_count"), "2");
    assert_eq!(field_value(&pairs, "dual_culture_active_load"), "0.25");
    assert_eq!(field_value(&pairs, "counterfactual_cash_drift"), "0");
    assert_eq!(field_value(&pairs, "step_us_p99"), "14.25");
    assert_eq!(field_value(&pairs, "dual_eval_ns"), "1.85");
    assert_eq!(field_value(&pairs, "counterfactual_ms"), "0.42");

    // Exact inclusive boundary endpoints must pass.
    let min_bounds = ConvergenceScorecard {
        quarters: 1,
        total_people: 0,
        synced_cars: 0,
        town_ambient_db: 30.0,
        barge_in_count: 0,
        dual_culture_active_load: 0.0,
        counterfactual_cash_drift: 0,
        step_us_p99: 0.0,
        dual_eval_ns: 0.0,
        counterfactual_ms: 0.0,
    };
    assert!(min_bounds.pass());
    let min_pairs = parse_flat_json_object(&min_bounds.to_json());
    assert_eq!(field_value(&min_pairs, "pass"), "true");
    assert_eq!(field_value(&min_pairs, "town_ambient_db"), "30.00");
    assert_eq!(field_value(&min_pairs, "dual_culture_active_load"), "0.00");

    let max_bounds = ConvergenceScorecard {
        town_ambient_db: 90.0,
        dual_culture_active_load: 1.0,
        ..min_bounds
    };
    assert!(max_bounds.pass());
    let max_pairs = parse_flat_json_object(&max_bounds.to_json());
    assert_eq!(field_value(&max_pairs, "pass"), "true");
    assert_eq!(field_value(&max_pairs, "town_ambient_db"), "90.00");
    assert_eq!(field_value(&max_pairs, "dual_culture_active_load"), "1.00");
}

#[test]
fn convergence_scorecard_rejects_cash_drift_zero_quarters_and_out_of_range_bounds() {
    let base = valid_baseline_scorecard();

    // Non-zero cash drift (positive, negative, and extreme i128).
    for drift in [1_i128, -1, 5_000, -99_999, i128::MAX, i128::MIN] {
        let card = ConvergenceScorecard {
            counterfactual_cash_drift: drift,
            ..base
        };
        assert!(!card.pass(), "non-zero drift {drift} must fail pass()");
        let pairs = parse_flat_json_object(&card.to_json());
        assert_eq!(field_value(&pairs, "pass"), "false");
        assert_eq!(
            field_value(&pairs, "counterfactual_cash_drift"),
            drift.to_string()
        );
    }

    // Zero quarters must fail.
    let zero_q = ConvergenceScorecard { quarters: 0, ..base };
    assert!(!zero_q.pass(), "quarters == 0 must fail pass()");
    let zero_q_pairs = parse_flat_json_object(&zero_q.to_json());
    assert_eq!(field_value(&zero_q_pairs, "pass"), "false");
    assert_eq!(field_value(&zero_q_pairs, "quarters"), "0");

    // Out-of-range town_ambient_db (< 30.0 or > 90.0).
    for bad_db in [29.99_f32, 90.01, -5.0] {
        let card = ConvergenceScorecard {
            town_ambient_db: bad_db,
            ..base
        };
        assert!(!card.pass(), "out-of-range town_ambient_db {bad_db} must fail");
        let pairs = parse_flat_json_object(&card.to_json());
        assert_eq!(field_value(&pairs, "pass"), "false");
        if bad_db < 0.0 {
            assert_eq!(field_value(&pairs, "town_ambient_db"), "null");
        }
    }

    // Out-of-range dual_culture_active_load (< 0.0 or > 1.0).
    for bad_load in [-0.01_f32, 1.01] {
        let card = ConvergenceScorecard {
            dual_culture_active_load: bad_load,
            ..base
        };
        assert!(
            !card.pass(),
            "out-of-range dual_culture_active_load {bad_load} must fail"
        );
        let pairs = parse_flat_json_object(&card.to_json());
        assert_eq!(field_value(&pairs, "pass"), "false");
        if bad_load < 0.0 {
            assert_eq!(field_value(&pairs, "dual_culture_active_load"), "null");
        }
    }

    // Negative timing metrics fail pass() and emit JSON null.
    let neg_step = ConvergenceScorecard { step_us_p99: -0.1, ..base };
    assert!(!neg_step.pass());
    assert_eq!(
        field_value(&parse_flat_json_object(&neg_step.to_json()), "step_us_p99"),
        "null"
    );

    let neg_eval = ConvergenceScorecard { dual_eval_ns: -1.0, ..base };
    assert!(!neg_eval.pass());
    assert_eq!(
        field_value(&parse_flat_json_object(&neg_eval.to_json()), "dual_eval_ns"),
        "null"
    );

    let neg_cf = ConvergenceScorecard { counterfactual_ms: -0.01, ..base };
    assert!(!neg_cf.pass());
    assert_eq!(
        field_value(&parse_flat_json_object(&neg_cf.to_json()), "counterfactual_ms"),
        "null"
    );
}

#[test]
fn convergence_scorecard_non_finite_floats_serialize_as_strict_rfc8259_null() {
    let base = valid_baseline_scorecard();

    for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_db = ConvergenceScorecard {
            town_ambient_db: bad_f32,
            ..base
        };
        assert!(!bad_db.pass());
        let db_pairs = parse_flat_json_object(&bad_db.to_json());
        assert_eq!(field_value(&db_pairs, "pass"), "false");
        assert_eq!(field_value(&db_pairs, "town_ambient_db"), "null");

        let bad_load = ConvergenceScorecard {
            dual_culture_active_load: bad_f32,
            ..base
        };
        assert!(!bad_load.pass());
        let load_pairs = parse_flat_json_object(&bad_load.to_json());
        assert_eq!(field_value(&load_pairs, "pass"), "false");
        assert_eq!(field_value(&load_pairs, "dual_culture_active_load"), "null");
    }

    for bad_f64 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_step = ConvergenceScorecard {
            step_us_p99: bad_f64,
            ..base
        };
        assert!(!bad_step.pass());
        let step_pairs = parse_flat_json_object(&bad_step.to_json());
        assert_eq!(field_value(&step_pairs, "pass"), "false");
        assert_eq!(field_value(&step_pairs, "step_us_p99"), "null");

        let bad_eval = ConvergenceScorecard {
            dual_eval_ns: bad_f64,
            ..base
        };
        assert!(!bad_eval.pass());
        let eval_pairs = parse_flat_json_object(&bad_eval.to_json());
        assert_eq!(field_value(&eval_pairs, "pass"), "false");
        assert_eq!(field_value(&eval_pairs, "dual_eval_ns"), "null");

        let bad_cf = ConvergenceScorecard {
            counterfactual_ms: bad_f64,
            ..base
        };
        assert!(!bad_cf.pass());
        let cf_pairs = parse_flat_json_object(&bad_cf.to_json());
        assert_eq!(field_value(&cf_pairs, "pass"), "false");
        assert_eq!(field_value(&cf_pairs, "counterfactual_ms"), "null");
    }

    // All 5 float fields simultaneously poisoned must still yield strict RFC-8259 JSON.
    let all_poisoned = ConvergenceScorecard {
        town_ambient_db: f32::NAN,
        dual_culture_active_load: f32::INFINITY,
        step_us_p99: f64::NEG_INFINITY,
        dual_eval_ns: f64::NAN,
        counterfactual_ms: f64::INFINITY,
        ..base
    };
    assert!(!all_poisoned.pass());
    let poisoned_pairs = parse_flat_json_object(&all_poisoned.to_json());
    assert_eq!(field_value(&poisoned_pairs, "pass"), "false");
    assert_eq!(field_value(&poisoned_pairs, "town_ambient_db"), "null");
    assert_eq!(field_value(&poisoned_pairs, "dual_culture_active_load"), "null");
    assert_eq!(field_value(&poisoned_pairs, "step_us_p99"), "null");
    assert_eq!(field_value(&poisoned_pairs, "dual_eval_ns"), "null");
    assert_eq!(field_value(&poisoned_pairs, "counterfactual_ms"), "null");
}

#[test]
fn convergence_scorecard_live_snapshot_from_society_road_dual_and_acoustics() {
    const QUARTERS: usize = 4;
    const TOTAL_PEOPLE: u32 = 12_000;
    const DRIVER_COUNT: u32 = 48;
    const EVAL_RESIDENTS: u32 = 256;

    let graph = SimpleRoadGraph::ring(24, QUARTERS as u16);
    let ledger = SupplyLedger::new(250_000, 120_000, 400_000, 600);
    let mut soc = SocietyState::new(&graph, ledger);

    for r in 0..DRIVER_COUNT {
        let added = soc.traffic.add_driver(DriverState::from_resident(
            r,
            r % 24,
            r % 6,
            (r + 5) % 6,
            if r % 12 == 0 { 0.45 } else { 0.0 },
            0.15,
            r % 8 == 0,
            false,
        ));
        assert!(added, "driver {r} must attach to valid ring road edge");
    }

    // Seed ambient culture + two physical incidents in town 0 (edges 0 and 4 both map to town 0).
    let _ = soc
        .media
        .broadcast(
            0,
            MemeKind::Cultural,
            OutletKind::Eristagram,
            u32::MAX,
            "Harbor lantern festival",
        )
        .expect("town 0 cultural broadcast must succeed");
    let (_, crash_meme) = soc
        .report_incident(
            &graph,
            HostIncident::Crash {
                edge: 0,
                driver: 0,
                severity_u8: 3,
            },
            None,
        )
        .expect("crash incident on valid edge 0 must succeed");
    assert!(crash_meme.is_some(), "crash must emit town 0 traffic alert");
    let (_, supply_meme) = soc
        .report_incident(
            &graph,
            HostIncident::SupplyShortage {
                town: 0,
                depot_edge: 4,
                deficit_units: 30,
            },
            None,
        )
        .expect("supply shortage incident on valid edge 4 must succeed");
    assert!(supply_meme.is_some(), "shortage must emit town 0 supply alert");

    assert!(soc.ledger.pay_household_to_merchant(2_500));
    assert!(soc.ledger.pay_treasury_to_merchant(5_000));
    assert_eq!(soc.ledger.delta_cents(), 0);

    // DualCultureField projection and inline per-resident evaluation timing.
    let dual = soc.town_dual_culture(0);
    assert_eq!(dual, DualCultureField::from_town(&soc.media, 0));
    assert!(
        dual.active_load() > 0.0 && dual.active_load() <= 1.0,
        "expected positive bounded active_load, got {}",
        dual.active_load()
    );

    let t_eval = Instant::now();
    let mut affinity_acc = 0.0_f64;
    for id in 0..EVAL_RESIDENTS {
        let traits = PersonaTraits::from_resident(id, 0);
        let score = black_box(dual.eval_traits(traits));
        assert!(score.is_finite() && (-1.0..=1.0).contains(&score));
        affinity_acc += f64::from(score);
    }
    let dual_eval_ns = t_eval.elapsed().as_secs_f64() * 1e9 / f64::from(EVAL_RESIDENTS);
    black_box(affinity_acc);

    // Closed-loop town acoustic profile and AcousticRing barge-in count.
    let profile = soc.town_acoustic_profile(&graph, 0, TOTAL_PEOPLE, 15.0);
    assert_eq!(profile.total_people, TOTAL_PEOPLE);
    assert!(
        profile.ambient_db_spl.is_finite() && (30.0..=90.0).contains(&profile.ambient_db_spl),
        "live town ambient dB out of [30, 90]: {}",
        profile.ambient_db_spl
    );

    let mut ring = AcousticRing::new();
    let emitted = soc.collect_acoustics(0, &mut ring);
    assert_eq!(emitted, 3);
    assert!(ring.has_barge_in());
    let barge_in_count = ring.as_slice().iter().filter(|p| p.barge_in).count() as u32;
    assert_eq!(barge_in_count, 2);

    // Measure counterfactual shock fork vs baseline hour advance and verify zero cash drift.
    let t_cf = Instant::now();
    let mut counterfactual = soc.clone();
    let _ = counterfactual
        .report_incident(
            &graph,
            HostIncident::Fire {
                edge: 8,
                severity_u8: 3,
            },
            None,
        )
        .expect("counterfactual fire incident on valid edge 8 must succeed");
    counterfactual.step_hour(&graph);
    let counterfactual_ms = t_cf.elapsed().as_secs_f64() * 1e3;

    let t_step = Instant::now();
    soc.step_hour(&graph);
    let step_us_p99 = t_step.elapsed().as_secs_f64() * 1e6;

    assert_ne!(
        counterfactual.state_checksum(),
        soc.state_checksum(),
        "counterfactual fire shock must diverge society state checksum"
    );
    let counterfactual_cash_drift = counterfactual.ledger.delta_cents() - soc.ledger.delta_cents();
    assert_eq!(counterfactual_cash_drift, 0);

    let card = ConvergenceScorecard {
        quarters: QUARTERS,
        total_people: u64::from(profile.total_people),
        synced_cars: soc.traffic.drivers.len(),
        town_ambient_db: profile.ambient_db_spl,
        barge_in_count,
        dual_culture_active_load: dual.active_load(),
        counterfactual_cash_drift,
        step_us_p99,
        dual_eval_ns,
        counterfactual_ms,
    };

    assert!(card.pass(), "live convergence scorecard must pass: {}", card.to_json());
    let json = card.to_json();
    let pairs = parse_flat_json_object(&json);
    assert_eq!(pairs.len(), 11);
    assert_eq!(field_value(&pairs, "pass"), "true");
    assert_eq!(field_value(&pairs, "quarters"), "4");
    assert_eq!(field_value(&pairs, "total_people"), "12000");
    assert_eq!(field_value(&pairs, "synced_cars"), "48");
    assert_eq!(field_value(&pairs, "barge_in_count"), "2");
    assert_eq!(field_value(&pairs, "counterfactual_cash_drift"), "0");
}
