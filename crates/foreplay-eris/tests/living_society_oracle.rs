// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Golden end-to-end Living Society oracle, negative edge tests, real 60-day
//! (`1,440`-hour) determinism check, and 10k-resident × 1k-edge `--release` bench.

use foreplay_eris::society::{
    BodyBridge, DispatchKind, DriverReason, DriverState, HostIncident, MAX_ACTIVE_MEMES,
    MacroTraffic, MemeKind, OutletKind, PersonaTraits, PhoneFeedCard, RoadGraph, SimpleEdge,
    SimpleRoadGraph, SocietyScorecard, SocietyState, SupplyLedger, TownMedia,
};
use std::hint::black_box;
use std::time::Instant;

struct TestBridge {
    focus: u32,
    promoted: Vec<(u32, u32)>,
    dispatched: Vec<(DispatchKind, u32, u32)>,
}

impl BodyBridge for TestBridge {
    fn focus_edge(&self) -> Option<u32> {
        Some(self.focus)
    }

    fn on_promote_driver(&mut self, resident: u32, edge: u32, _speed_mps: f32, _alert_level: u8) {
        self.promoted.push((resident, edge));
    }

    fn on_dispatch(&mut self, kind: DispatchKind, target_edge: u32, incident_id: u32) {
        self.dispatched.push((kind, target_edge, incident_id));
    }
}

#[test]
fn golden_causal_chain_clearing_media_preemption_and_bfs_promotion() {
    assert_eq!(std::mem::size_of::<PersonaTraits>(), 8);
    let graph = SimpleRoadGraph::ring(16, 2);
    let ledger = SupplyLedger::new(100_000, 50_000, 80_000, 500);
    let mut soc = SocietyState::new(&graph, ledger);

    // Real resident drivers: one drunk+late on edge 4 (dist 0), one at dist 3, others around ring.
    let drunk = DriverState::from_resident(1, 4, 0, 8, 0.75, 0.2, true, false);
    assert_eq!(drunk.reason, DriverReason::Drunk);
    assert!(!drunk.belt);
    assert!(drunk.risk_score() > 0.7);
    assert!(soc.traffic.add_driver(DriverState::from_resident(50, 7, 0, 8, 0.0, 0.1, false, false)));
    assert!(soc.traffic.add_driver(drunk));
    for r in 2..20u32 {
        assert!(soc.traffic.add_driver(DriverState::from_resident(r, r % 16, 0, 8, 0.0, 0.1, false, false)));
    }
    // Reject OOB edge driver and OOB incident cleanly.
    assert!(!soc.traffic.add_driver(DriverState::from_resident(999, 999, 0, 0, 0.0, 0.0, false, false)));
    assert!(soc.report_incident(&graph, HostIncident::RoadBlock { edge: 999, severity_u8: 1 }, None).is_none());

    // Fatigue & backlash tracked separately; max-skeptic resists fresh ad; repeat_broadcast sorts.
    let ad_id = soc.media.broadcast(0, MemeKind::ProductAd, OutletKind::Tv, u32::MAX, "MegaCola: cheapest! ☕").unwrap();
    let max_skep = PersonaTraits { skepticism: 255, social: 0, status: 0, impulsive: 0, town: 0, salt: 0 };
    assert!(!soc.media.react(max_skep, ad_id).unwrap().adopted, "max skeptic must resist fresh ad");
    assert!(!soc.media.repeat_broadcast(ad_id, 0), "times==0 must be a no-op");
    assert!(soc.media.repeat_broadcast(ad_id, 12));
    assert!(!soc.media.apply_reality_check(ad_id, f32::NAN), "NaN contradiction rejected");
    assert!(soc.media.apply_reality_check(ad_id, 0.6));
    let ad_entry = soc.media.active_in(0).iter().find(|m| m.id == ad_id).unwrap();
    assert!(ad_entry.fatigue > 0.5 && ad_entry.backlash > 0.5);
    assert!(soc.media.react(max_skep, ad_id).unwrap().flipped_negative);

    // Mutate rejects identical headline (no self-cycle).
    assert!(soc.media.mutate(ad_id, "MegaCola: cheapest! ☕").is_none());
    let mut_id = soc.media.mutate(ad_id, "MegaCola got roasted").unwrap();
    assert_ne!(mut_id, ad_id);

    // Cross-town isolation: town 1 stays untouched by town 0 flood.
    let t1_alert = soc.media.broadcast(1, MemeKind::News, OutletKind::Radio, 1, "Town 1 storm warning").unwrap();
    for i in 0..40u32 {
        let _ = soc.media.broadcast(0, MemeKind::Cultural, OutletKind::Eristagram, u32::MAX, format!("trend {i}"));
    }
    assert_eq!(soc.media.active_in(0).len(), MAX_ACTIVE_MEMES);
    assert_eq!(soc.media.active_in(1).len(), 1);
    assert_eq!(soc.media.active_in(1)[0].id, t1_alert);

    // Physical incident: drunk/late crash on edge 4.
    let mut bridge = TestBridge { focus: 4, promoted: Vec::new(), dispatched: Vec::new() };
    let (inc_id, alert_id) = soc
        .report_incident(&graph, HostIncident::Crash { edge: 4, driver: 1, severity_u8: 3 }, Some(&mut bridge))
        .expect("valid edge");
    assert!(inc_id >= 1 && alert_id.is_some());
    assert!(soc.traffic.edges[4].congestion > 0.35);
    assert!(soc.traffic.edges[4].hazard_at(soc.hour) > soc.traffic.edges[4].hazard_at((soc.hour + 12) % 24));
    assert_eq!(bridge.dispatched.len(), 3);

    // Supply shortage triggers Freight dispatch & stock reconciliation.
    soc.report_incident(&graph, HostIncident::SupplyShortage { town: 0, depot_edge: 2, deficit_units: 40 }, Some(&mut bridge));
    assert_eq!(soc.ledger.depot_stock_units, 460);
    assert_eq!(soc.ledger.delayed_units, 40);

    // Zero-sum economy transfers + overdraft rejection.
    assert!(soc.ledger.pay_household_to_merchant(1_500));
    assert!(soc.ledger.pay_treasury_to_merchant(4_200));
    assert!(!soc.ledger.pay_household_to_merchant(999_999_999));
    assert_eq!(soc.ledger.delta_cents(), 0);

    // Breaking alert preempts trends in town 0 phone feed.
    let mut feed: Vec<PhoneFeedCard> = Vec::new();
    soc.media.fill_phone_feed(0, 4, &mut feed);
    assert!(feed[0].urgent);

    // BFS promote_nearest places edge-4 (dist 0) strictly before edge-7 (dist 3).
    let promoted = soc.traffic.promote_nearest(&graph, &mut bridge, 4);
    assert_eq!(promoted, 4);
    assert_eq!(bridge.promoted[0].1, 4, "closest driver at focus edge must promote first");

    // Stepping 1 hour resolves all 4 dispatches, clears blockage & freight deficit, decays bad_hours.
    let bad_before = soc.traffic.edges[4].bad_hours[((soc.hour % 24) / 3) as usize];
    soc.step_hour(&graph);
    assert_eq!(soc.traffic.edges[4].blocked_vehicles, 0);
    assert_eq!(soc.traffic.dispatches.len(), 0);
    assert_eq!(soc.traffic.resolved_dispatches, 4);
    assert_eq!(soc.ledger.delayed_units, 0);
    assert_eq!(soc.ledger.depot_stock_units, 500);
    assert!(soc.traffic.edges[4].bad_hours[2] < bad_before);

    let card = SocietyScorecard {
        causal_chain_complete: true,
        money_delta_cents: soc.ledger.delta_cents(),
        active_memes: soc.media.active_in(0).len(),
        bytes_per_person_added: 0,
        promoted_drivers: promoted,
        dispatches: bridge.dispatched.len(),
        resolved_dispatches: soc.traffic.resolved_dispatches,
        late_shift_events: soc.traffic.late_shift_events,
        supply_delay_events: soc.traffic.supply_delay_events,
        determinism_checksum: soc.state_checksum(),
        step_us_p50: 1.0,
        step_us_p99: 2.0,
    };
    assert!(card.pass(), "{}", card.to_json());
    assert!(card.to_json().contains("\"money_delta_cents\":0"));

    // RFC-8259 JSON guard on NaN/inf.
    let mut bad_card = card;
    bad_card.step_us_p50 = f64::NAN;
    assert!(!bad_card.pass());
    assert!(bad_card.to_json().contains("\"step_us_p50\":null"));
}

#[test]
fn edge_cases_interrupt_saturation_disconnected_graph_and_checksum_sensitivity() {
    // 1. Default IDs start at 1.
    assert_eq!(TownMedia::default().next_id(), 1);
    assert_eq!(MacroTraffic::default().next_incident_id, 1);

    // 2. Empty graph never panics.
    let empty = SimpleRoadGraph::new(Vec::new());
    assert_eq!(empty.edge_count(), 0);
    let mut soc_empty = SocietyState::new(&empty, SupplyLedger::new(0, 0, 0, 0));
    soc_empty.step_hour(&empty);

    // 3. 32 breaking interrupts refuse incoming rumors without evicting any alert.
    let mut media = TownMedia::new();
    for i in 0..MAX_ACTIVE_MEMES {
        assert!(media.broadcast(0, MemeKind::News, OutletKind::Radio, i as u32, format!("alert {i}")).is_some());
    }
    assert!(media.broadcast(0, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "gossip").is_none());
    assert!(media.active_in(0).iter().all(|m| m.kind.is_interrupt()));

    // 4. Disconnected graph keeps drivers strictly inside their component.
    let disc = SimpleRoadGraph::new(vec![
        SimpleEdge { length_m: 100.0, free_speed_mps: 10.0, capacity: 10, town: 0, neighbors: vec![1] },
        SimpleEdge { length_m: 100.0, free_speed_mps: 10.0, capacity: 10, town: 0, neighbors: vec![0] },
        SimpleEdge { length_m: 100.0, free_speed_mps: 10.0, capacity: 10, town: 1, neighbors: vec![] },
    ]);
    let mut soc_d = SocietyState::new(&disc, SupplyLedger::new(0, 0, 0, 0));
    assert!(soc_d.traffic.add_driver(DriverState::from_resident(1, 0, 0, 1, 0.0, 0.0, false, false)));
    assert!(soc_d.traffic.add_driver(DriverState::from_resident(2, 2, 2, 2, 0.0, 0.0, false, false)));
    for _ in 0..10 {
        soc_d.step_hour(&disc);
        assert!(soc_d.traffic.drivers[0].edge <= 1, "must stay in component A");
        assert_eq!(soc_d.traffic.drivers[1].edge, 2, "isolated edge stays put");
    }

    // 5. Checksum catches driver state, dispatch ETA, and meme metadata mutations.
    let base = soc_d.state_checksum();
    soc_d.traffic.drivers[0].drunk = 0.8;
    assert_ne!(base, soc_d.state_checksum());
    let h_after_drunk = soc_d.state_checksum();
    soc_d.media.broadcast(0, MemeKind::Rumor, OutletKind::Radio, 0, "hi");
    assert_ne!(h_after_drunk, soc_d.state_checksum());

    // 6. SupplyLedger i128 overflow safety + zero-sum stock conservation (no phantom restock).
    let huge = SupplyLedger::new(i64::MAX, 10, 20, 0);
    assert_eq!(huge.delta_cents(), 0);
    let mut stock_soc = SocietyState::new(&disc, SupplyLedger::new(0, 0, 0, 10));
    stock_soc.report_incident(&disc, HostIncident::SupplyShortage { town: 0, depot_edge: 0, deficit_units: 40 }, None).unwrap();
    assert_eq!(stock_soc.ledger.depot_stock_units, 0);
    assert_eq!(stock_soc.ledger.delayed_units, 10, "cannot delay more stock than exists");
    let h_before_eta = stock_soc.state_checksum();
    stock_soc.traffic.dispatches[0].eta_seconds += 1;
    assert_ne!(h_before_eta, stock_soc.state_checksum(), "checksum must detect dispatch ETA mutation");
    stock_soc.step_hour(&disc);
    assert_eq!(stock_soc.ledger.depot_stock_units, 10, "zero phantom stock minted on Freight arrival");
    assert_eq!(stock_soc.ledger.delayed_units, 0);
}

#[test]
fn step_edges_is_timestep_invariant_and_preserves_sub_half_hour_decay() {
    let graph = SimpleRoadGraph::ring(16, 2);
    let make = || {
        let mut soc = SocietyState::new(&graph, SupplyLedger::new(0, 0, 0, 0));
        soc.traffic
            .add_driver(DriverState::from_resident(1, 0, 0, 8, 0.0, 0.0, false, false));
        soc.traffic.edges[4].bad_hours[((soc.hour % 24) / 3) as usize] = 100;
        soc
    };
    let bin = ((make().hour % 24) / 3) as usize;

    // dt == 0 must not move drivers or decay bad_hours.
    let mut zero = make();
    zero.traffic.step_edges(&graph, zero.hour, 0, &mut zero.ledger);
    assert_eq!(zero.traffic.drivers[0].edge, 0);
    assert_eq!(zero.traffic.drivers[0].edge_progress_m, 0.0);
    assert_eq!(zero.traffic.edges[4].bad_hours[bin], 100);

    // 1x 3600s, 60x 60s, and 3600x 1s must produce identical bad_hours decay (100 -> 98)
    // and identical edge traversal + progress within float rounding.
    let mut coarse = make();
    coarse
        .traffic
        .step_edges(&graph, coarse.hour, 3_600, &mut coarse.ledger);

    let mut min_step = make();
    for _ in 0..60 {
        min_step
            .traffic
            .step_edges(&graph, min_step.hour, 60, &mut min_step.ledger);
    }

    let mut sec_step = make();
    for _ in 0..3_600 {
        sec_step
            .traffic
            .step_edges(&graph, sec_step.hour, 1, &mut sec_step.ledger);
    }

    assert_eq!(coarse.traffic.edges[4].bad_hours[bin], 98);
    assert_eq!(min_step.traffic.edges[4].bad_hours[bin], 98);
    assert_eq!(sec_step.traffic.edges[4].bad_hours[bin], 98);
    assert_eq!(coarse.traffic.decay_remainder_s, 0);
    assert_eq!(min_step.traffic.decay_remainder_s, 0);
    assert_eq!(sec_step.traffic.decay_remainder_s, 0);

    assert_eq!(min_step.traffic.drivers[0].edge, coarse.traffic.drivers[0].edge);
    assert_eq!(sec_step.traffic.drivers[0].edge, coarse.traffic.drivers[0].edge);
    assert!(
        (min_step.traffic.drivers[0].edge_progress_m - coarse.traffic.drivers[0].edge_progress_m)
            .abs()
            < 0.5
    );
    assert!(
        (sec_step.traffic.drivers[0].edge_progress_m - coarse.traffic.drivers[0].edge_progress_m)
            .abs()
            < 1.0
    );
}

#[test]
fn real_60_day_determinism_and_10k_resident_1day_bench() {
    // Part A: True 60 days (1,440 hours) determinism check.
    let g_small = SimpleRoadGraph::ring(64, 4);
    let run_60d = |salt: u32| -> u64 {
        let mut soc = SocietyState::new(&g_small, SupplyLedger::new(500_000, 250_000, 900_000, 2_000));
        for r in 0..400u32 {
            soc.traffic.add_driver(DriverState::from_resident(r + salt, r % 64, 0, 16, 0.0, 0.1, r % 9 == 0, false));
        }
        for h in 0..(60 * 24u32) {
            if h % 48 == 0 {
                soc.report_incident(&g_small, HostIncident::Crash { edge: (h * 7) % 64, driver: h % 400, severity_u8: 2 }, None);
            }
            soc.step_hour(&g_small);
        }
        soc.state_checksum()
    };
    let (a, b, c) = (run_60d(0), run_60d(0), run_60d(1));
    assert_eq!(a, b, "60-day (1,440 h) run must be bit-identical");
    assert_ne!(a, c, "1-bit input change must diverge checksum");

    // Part B: 10,000 residents x 1,000 edges x 24 hours (1 full simulated day).
    let g_big = SimpleRoadGraph::ring(1_000, 10);
    let mut soc = SocietyState::new(&g_big, SupplyLedger::new(1_000_000, 500_000, 2_000_000, 10_000));
    for r in 0..10_000u32 {
        soc.traffic.add_driver(DriverState::from_resident(
            r,
            r % 1_000,
            r % 100,
            (r + 17) % 100,
            if r % 20 == 0 { 0.5 } else { 0.0 },
            0.15,
            r % 11 == 0,
            false,
        ));
    }
    let mut times = Vec::with_capacity(24);
    for h in 0..24u32 {
        if h == 8 {
            soc.report_incident(&g_big, HostIncident::Crash { edge: 420, driver: 20, severity_u8: 3 }, None);
        }
        let t0 = Instant::now();
        soc.step_hour(&g_big);
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    black_box(&soc);
    times.sort_by(f64::total_cmp);
    let (p50, p99) = (times[times.len() / 2], times[(times.len() * 99) / 100]);
    println!(
        "10k residents x 1k edges step_hour (24h): p50={p50:.1}us p99={p99:.1}us | 60d_checksum=0x{a:016x}"
    );
}
