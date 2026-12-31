// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Root-invariant regression tests for `foreplay-eris::society`:
//! - Signed-zero normalization in [`SocietyScorecard`] and [`ConvergenceScorecard`] JSON.
//! - Signed-zero normalization in [`CitySocietyBridge`] snapshots and ambient mood.
//! - Exact parity of [`TownMedia::barge_in_count`] with the live interrupt predicate.

use foreplay_eris::living::city::{City, Report};
use foreplay_eris::society::{
    CitySocietyBridge, ConvergenceScorecard, DualCultureField, MemeKind, OutletKind,
    SocietyScorecard, TownMedia,
};

fn base_society_scorecard() -> SocietyScorecard {
    SocietyScorecard {
        causal_chain_complete: true,
        money_delta_cents: 0,
        active_memes: 2,
        bytes_per_person_added: 0,
        promoted_drivers: 4,
        dispatches: 2,
        resolved_dispatches: 2,
        late_shift_events: 1,
        supply_delay_events: 1,
        determinism_checksum: 0x0123_4567_89ab_cdef,
        step_us_p50: 1.5,
        step_us_p99: 4.25,
    }
}

fn base_convergence_scorecard() -> ConvergenceScorecard {
    ConvergenceScorecard {
        quarters: 4,
        total_people: 10_000,
        synced_cars: 128,
        town_ambient_db: 48.0,
        barge_in_count: 1,
        dual_culture_active_load: 0.25,
        counterfactual_cash_drift: 0,
        step_us_p99: 12.0,
        dual_eval_ns: 2.5,
        counterfactual_ms: 0.75,
    }
}

#[test]
fn scorecard_normalizes_signed_zero_and_never_emits_negative_zero() {
    let soc_neg_zero = SocietyScorecard {
        step_us_p50: -0.0,
        step_us_p99: -0.0,
        ..base_society_scorecard()
    };
    assert!(soc_neg_zero.pass());
    let soc_json = soc_neg_zero.to_json();
    assert!(soc_json.contains("\"step_us_p50\":0.00"), "{soc_json}");
    assert!(soc_json.contains("\"step_us_p99\":0.00"), "{soc_json}");
    assert!(!soc_json.contains("-0.00"), "{soc_json}");
    assert!(!soc_json.contains("-0.0"), "{soc_json}");

    let conv_neg_zero = ConvergenceScorecard {
        dual_culture_active_load: -0.0_f32,
        step_us_p99: -0.0_f64,
        dual_eval_ns: -0.0_f64,
        counterfactual_ms: -0.0_f64,
        ..base_convergence_scorecard()
    };
    assert!(conv_neg_zero.pass());
    let conv_json = conv_neg_zero.to_json();
    assert!(
        conv_json.contains("\"dual_culture_active_load\":0.00"),
        "{conv_json}"
    );
    assert!(conv_json.contains("\"step_us_p99\":0.00"), "{conv_json}");
    assert!(conv_json.contains("\"dual_eval_ns\":0.00"), "{conv_json}");
    assert!(
        conv_json.contains("\"counterfactual_ms\":0.00"),
        "{conv_json}"
    );
    assert!(!conv_json.contains("-0.00"), "{conv_json}");
    assert!(!conv_json.contains("-0.0"), "{conv_json}");

    // Even an out-of-range -0.0 town_ambient_db must serialize as 0.00, not -0.00.
    let conv_db_neg_zero = ConvergenceScorecard {
        town_ambient_db: -0.0_f32,
        ..base_convergence_scorecard()
    };
    assert!(!conv_db_neg_zero.pass());
    let conv_db_json = conv_db_neg_zero.to_json();
    assert!(
        conv_db_json.contains("\"town_ambient_db\":0.00"),
        "{conv_db_json}"
    );
    assert!(!conv_db_json.contains("-0.00"), "{conv_db_json}");
    assert!(!conv_db_json.contains("-0.0"), "{conv_db_json}");

    // Tiny strictly negative values fail pass() and emit JSON null (never -0.00).
    for tiny in [-1e-6_f64, -0.001_f64] {
        let soc_tiny = SocietyScorecard {
            step_us_p50: tiny,
            step_us_p99: tiny,
            ..base_society_scorecard()
        };
        assert!(!soc_tiny.pass(), "tiny negative {tiny} must fail pass()");
        let j = soc_tiny.to_json();
        assert!(j.contains("\"step_us_p50\":null"), "{j}");
        assert!(j.contains("\"step_us_p99\":null"), "{j}");
        assert!(!j.contains("-0.00"), "{j}");
        assert!(!j.contains("-0.0"), "{j}");

        let conv_tiny = ConvergenceScorecard {
            town_ambient_db: tiny as f32,
            dual_culture_active_load: tiny as f32,
            step_us_p99: tiny,
            dual_eval_ns: tiny,
            counterfactual_ms: tiny,
            ..base_convergence_scorecard()
        };
        assert!(!conv_tiny.pass(), "tiny negative {tiny} must fail pass()");
        let cj = conv_tiny.to_json();
        assert!(cj.contains("\"town_ambient_db\":null"), "{cj}");
        assert!(cj.contains("\"dual_culture_active_load\":null"), "{cj}");
        assert!(cj.contains("\"step_us_p99\":null"), "{cj}");
        assert!(cj.contains("\"dual_eval_ns\":null"), "{cj}");
        assert!(cj.contains("\"counterfactual_ms\":null"), "{cj}");
        assert!(!cj.contains("-0.00"), "{cj}");
        assert!(!cj.contains("-0.0"), "{cj}");
    }
}

#[test]
fn city_bridge_normalizes_signed_zero_and_tiny_negatives() {
    let mut city = City::new(7, 3, 8);
    city.quarters[0].report = Report {
        worth: -0.0,
        rough: -0.0,
        rent: 0,
        rooms: 0,
        posts: 0,
        idle: 0,
        people: 12,
    };
    city.quarters[1].report = Report {
        worth: -1e-6,
        rough: -1e-6,
        rent: -100,
        rooms: 0,
        posts: 0,
        idle: 0,
        people: 8,
    };
    city.quarters[2].report = Report {
        worth: -0.001,
        rough: -0.001,
        rent: 0,
        rooms: 0,
        posts: 0,
        idle: 0,
        people: 5,
    };

    let bridge = CitySocietyBridge::from_city(&city);
    for (q_idx, snap) in bridge.snapshots().iter().enumerate() {
        assert_eq!(snap.rough, 0.0, "q{q_idx} rough");
        assert!(!snap.rough.is_sign_negative(), "q{q_idx} rough sign bit");
        assert_eq!(snap.rough.to_bits(), 0.0_f32.to_bits(), "q{q_idx} rough bits");
        assert_eq!(snap.worth, 0.1, "q{q_idx} worth");
        assert!(!snap.worth.is_sign_negative(), "q{q_idx} worth sign bit");
        for (c_idx, &ch) in snap.dual_culture.channels.iter().enumerate() {
            assert!(ch.is_finite(), "q{q_idx} ch[{c_idx}] finite");
            assert!(
                !ch.is_sign_negative(),
                "q{q_idx} ch[{c_idx}] must be +0.0 or positive, got {ch:?}"
            );
            assert_ne!(format!("{ch:.1}"), "-0.0");
            assert_ne!(format!("{ch:.2}"), "-0.00");
        }
    }

    let mood = bridge.mean_ambient_mood();
    for (c_idx, &ch) in mood.channels.iter().enumerate() {
        assert!(ch.is_finite(), "mood ch[{c_idx}] finite");
        assert!(
            !ch.is_sign_negative(),
            "mood ch[{c_idx}] must be +0.0 or positive, got {ch:?}"
        );
        assert_ne!(format!("{ch:.1}"), "-0.0");
        assert_ne!(format!("{ch:.2}"), "-0.00");
    }

    // Empty city yields strictly +0.0 channels.
    let empty = City::new(7, 0, 8);
    let empty_mood = CitySocietyBridge::from_city(&empty).mean_ambient_mood();
    assert_eq!(empty_mood, DualCultureField::default());
    for &ch in &empty_mood.channels {
        assert!(!ch.is_sign_negative());
        assert_eq!(ch.to_bits(), 0.0_f32.to_bits());
    }

    // Real negative backlash on channel[4] must remain preserved alongside +0.0 non-negative lanes.
    let mut mixed = City::new(11, 2, 8);
    mixed.quarters[0].report = Report {
        worth: -0.0,
        rough: -0.0,
        rent: 0,
        rooms: 0,
        posts: 0,
        idle: 0,
        people: 0,
    };
    mixed.quarters[1].report = Report {
        worth: -0.0,
        rough: 0.4,
        rent: 0,
        rooms: 0,
        posts: 0,
        idle: 2,
        people: 10,
    };
    let mixed_mood = CitySocietyBridge::from_city(&mixed).mean_ambient_mood();
    assert!(
        mixed_mood.channels[4] < 0.0,
        "genuine negative backlash must be preserved"
    );
    for (c_idx, &ch) in mixed_mood.channels.iter().enumerate() {
        if c_idx != 4 {
            assert!(
                !ch.is_sign_negative(),
                "mixed mood ch[{c_idx}] must not have negative sign bit"
            );
        }
    }
}

#[test]
fn town_media_barge_in_count_matches_interrupt_predicate() {
    let inline_count = |media: &TownMedia, town: u16| {
        media
            .active_in(town)
            .iter()
            .filter(|m| m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0)
            .count()
    };

    let mut media = TownMedia::new();
    // Empty media.
    assert_eq!(media.barge_in_count(0), 0);
    assert_eq!(media.barge_in_count(1), 0);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));

    // Non-interrupt entries must never count as barge-ins.
    let _ = media.broadcast(
        0,
        MemeKind::ProductAd,
        OutletKind::Ad,
        u32::MAX,
        "Buy shiny widgets",
    );
    let _ = media.broadcast(
        0,
        MemeKind::Rumor,
        OutletKind::Eristagram,
        u32::MAX,
        "Mayor spotted buying pies",
    );
    let _ = media.broadcast(
        0,
        MemeKind::Cultural,
        OutletKind::Newspaper,
        u32::MAX,
        "Harbor lantern festival",
    );
    assert_eq!(media.barge_in_count(0), 0);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));

    // Interrupt entries (News, TrafficAlert, SupplyAlert) start with sentiment 0.85 >= 0.0.
    let news_id = media
        .broadcast(0, MemeKind::News, OutletKind::Tv, 1, "Fire at pier")
        .expect("news broadcast");
    let traffic_id = media
        .broadcast(
            0,
            MemeKind::TrafficAlert,
            OutletKind::Radio,
            2,
            "Bridge lane blocked",
        )
        .expect("traffic broadcast");
    let _supply_id = media
        .broadcast(
            0,
            MemeKind::SupplyAlert,
            OutletKind::Radio,
            3,
            "Flour convoy delayed",
        )
        .expect("supply broadcast");
    let _other_town_id = media
        .broadcast(
            1,
            MemeKind::TrafficAlert,
            OutletKind::Radio,
            4,
            "Tunnel detour in town 1",
        )
        .expect("town 1 broadcast");

    assert_eq!(media.barge_in_count(0), 3);
    assert_eq!(media.barge_in_count(1), 1);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));
    assert_eq!(media.barge_in_count(1), inline_count(&media, 1));

    // Moderate contradiction keeps sentiment >= 0.0 (0.85 - 0.5 * 1.15 = 0.275).
    assert!(media.apply_reality_check(news_id, 0.5));
    assert_eq!(media.barge_in_count(0), 3);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));

    // Non-finite contradiction is rejected; alert stays live.
    assert!(!media.apply_reality_check(news_id, f32::NAN));
    assert_eq!(media.barge_in_count(0), 3);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));

    // High contradiction debunks the alert (0.85 - 0.74 * 1.15 = -0.001 < 0.0).
    assert!(media.apply_reality_check(traffic_id, 0.74));
    assert_eq!(media.barge_in_count(0), 2);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));

    // Full contradiction debunks news too.
    assert!(media.apply_reality_check(news_id, 1.0));
    assert_eq!(media.barge_in_count(0), 1);
    assert_eq!(media.barge_in_count(1), 1);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));
    assert_eq!(media.barge_in_count(1), inline_count(&media, 1));

    // Decay until all alerts expire (interrupts decay at 0.04/hr -> 26 hours removes all).
    for _ in 0..26 {
        media.decay_hour();
    }
    assert_eq!(media.barge_in_count(0), 0);
    assert_eq!(media.barge_in_count(1), 0);
    assert_eq!(media.barge_in_count(0), inline_count(&media, 0));
}
