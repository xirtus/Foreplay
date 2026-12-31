// SPDX-License-Identifier: MPL-2.0

use foreplay_eris::society::{HostIncident, SupplyLedger};
use foreplay_ir::IrScene;
use foreplay_player::PlayerRuntime;
use foreplay_player::society_runtime::SocietyRuntime;

fn make_crisis_society() -> SocietyRuntime {
    let ledger = SupplyLedger::new(100_000, 50_000, 50_000, 100);
    let mut society = SocietyRuntime::new(16, 4, ledger, 0x50C1_E771);
    assert_eq!(society.seed_commuters(12), 12);
    assert!(matches!(
        society.report_incident(HostIncident::Crash {
            edge: 0,
            driver: 1,
            severity_u8: 5,
        }),
        Some((_, Some(_)))
    ));
    assert!(matches!(
        society.report_incident(HostIncident::SupplyShortage {
            town: 0,
            depot_edge: 4,
            deficit_units: 40,
        }),
        Some((_, Some(_)))
    ));
    society
}

#[test]
fn player_runtime_society_none_and_degenerate_dt_are_safe() {
    let mut runtime = PlayerRuntime::new_headless(IrScene::new("SocietyNone"));
    assert!(runtime.society_runtime().is_none());
    assert!(runtime.society_runtime_mut().is_none());
    assert!(runtime.latest_society_receipt().is_none());

    for dt in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0 / 60.0] {
        let summary = runtime.step_frame(dt);
        assert!(!summary.paused);
        assert!(runtime.latest_society_receipt().is_none());
    }
}

#[test]
fn player_runtime_society_advances_deterministically_with_finite_acoustics() {
    let mut rt_a = PlayerRuntime::new_headless(IrScene::new("SocietyDetA"));
    let mut rt_b = PlayerRuntime::new_headless(IrScene::new("SocietyDetB"));

    rt_a.attach_society_runtime(make_crisis_society());
    rt_b.attach_society_runtime(make_crisis_society());
    assert!(rt_a.society_runtime().is_some());
    assert!(rt_a.latest_society_receipt().is_none());

    let mut frames = [[0.0_f32; 2]; 256];
    let rms_a = rt_a
        .society_runtime_mut()
        .expect("mutable society handle")
        .render_crowd_murmur(0, 12, 25.0, &mut frames);
    let rms_b = rt_b
        .society_runtime_mut()
        .expect("mutable society handle")
        .render_crowd_murmur(0, 12, 25.0, &mut frames);
    assert!(rms_a.is_finite() && rms_a > 0.0);
    assert_eq!(rms_a.to_bits(), rms_b.to_bits());

    let _ = rt_a.run_headless_ticks(4, 15.0);
    let _ = rt_b.run_headless_ticks(4, 15.0);

    let r_a = *rt_a
        .latest_society_receipt()
        .expect("receipt after 60s stepping");
    let r_b = *rt_b
        .latest_society_receipt()
        .expect("peer receipt after 60s stepping");
    assert_eq!(r_a, r_b);
    assert_eq!(r_a.ledger_delta_cents, 0);
    assert!(r_a.active_memes >= 2);
    assert!(r_a.barge_in_count >= 2);
    assert!(r_a.mean_congestion.is_finite() && r_a.mean_congestion > 0.0);
    assert!(r_a.active_dispatches >= 4);
    assert!(r_a.ambient_db_spl.is_finite());
    assert!(r_a.crowd_murmur_rms.is_finite() && r_a.crowd_murmur_rms == rms_a);
    assert!(r_a.sim_price_multiplier.is_finite() && r_a.sim_price_multiplier > 1.0);

    for bad_dt in [0.0, -0.0, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let _ = rt_a.step_frame(bad_dt);
        assert_eq!(
            rt_a.latest_society_receipt(),
            Some(&r_a),
            "degenerate dt={bad_dt} must not mutate society receipt"
        );
    }

    let _ = rt_a.step_frame(3_600.0);
    let _ = rt_b.step_frame(3_600.0);
    let r_a_hour = *rt_a.latest_society_receipt().expect("receipt after 1h");
    let r_b_hour = *rt_b.latest_society_receipt().expect("peer receipt after 1h");
    assert_eq!(r_a_hour, r_b_hour);
    assert_eq!(r_a_hour.hour, (r_a.hour + 1) % 24);
    assert_ne!(r_a_hour.checksum, r_a.checksum);
    assert!(r_a_hour.ambient_db_spl.is_finite());
    assert!(r_a_hour.crowd_murmur_rms.is_finite());

    // Re-attaching a fresh society clears the cached receipt until the next valid step.
    rt_a.attach_society_runtime(SocietyRuntime::new(
        8,
        2,
        SupplyLedger::new(20_000, 10_000, 10_000, 20),
        7,
    ));
    assert!(rt_a.latest_society_receipt().is_none());
    let _ = rt_a.step_frame(1.0);
    let fresh = *rt_a.latest_society_receipt().expect("fresh society receipt");
    assert_eq!(fresh.active_memes, 0);
    assert_eq!(fresh.barge_in_count, 0);
    assert_eq!(fresh.ledger_delta_cents, 0);
    assert!(fresh.ambient_db_spl.is_finite());
}
