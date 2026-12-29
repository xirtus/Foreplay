// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end tests, edge cases, and `--release` micro-benchmark for the
//! zero-alloc [`AcousticRing`] voice event bus on [`SocietyState`].

use foreplay_eris::society::acoustic_gossip::{ACOUSTIC_RING_CAP, emit_town_acoustics_fresh};
use foreplay_eris::society::{
    AcousticBroadcast, AcousticRing, HostIncident, MAX_ACTIVE_MEMES, MemeKind, OutletKind,
    SimpleRoadGraph, SocietyState, SupplyLedger, emit_town_acoustics,
};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn acoustic_broadcast_layout_defaults_and_checksum_invariance() {
    assert_eq!(std::mem::size_of::<AcousticBroadcast>(), 120);
    assert_eq!(ACOUSTIC_RING_CAP, 32);
    assert_eq!(ACOUSTIC_RING_CAP, MAX_ACTIVE_MEMES);

    let def_pkt = AcousticBroadcast::default();
    assert_eq!(def_pkt.meme_id, 0);
    assert_eq!(def_pkt.town, 0);
    assert_eq!(def_pkt.effort_code, 0);
    assert!(!def_pkt.barge_in);
    assert_eq!(def_pkt.range_m, 0.0);
    assert_eq!(def_pkt.headline_len, 0);
    assert_eq!(def_pkt.headline(), "");
    assert_eq!(def_pkt.viseme_hints, [0; 8]);

    let mut ring = AcousticRing::default();
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert!(ring.as_slice().is_empty());
    assert!(!ring.has_barge_in());
    assert!(!ring.was_seen(0));
    assert!(!ring.was_seen(1));

    let graph = SimpleRoadGraph::ring(8, 2);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(50_000, 20_000, 30_000, 200));
    let _ = society
        .report_incident(&graph, HostIncident::Crash { edge: 0, driver: 1, severity_u8: 2 }, None)
        .expect("crash incident on valid edge 0 must succeed");
    let before = society.state_checksum();
    assert_eq!(society.collect_acoustics(0, &mut ring), 1);
    assert_eq!(
        society.state_checksum(),
        before,
        "collect_acoustics must not mutate SocietyState or its checksum"
    );

    // Querying an empty/other town clears queued packets while keeping dedup history.
    ring.mark_seen(77);
    assert_eq!(society.collect_acoustics(1, &mut ring), 0);
    assert!(ring.is_empty());
    assert!(!ring.has_barge_in());
    assert!(ring.was_seen(77));
}

#[test]
fn society_incidents_priority_debunk_drain_mutation_and_reset_dedup() {
    // 16 edges across 2 towns: even edges -> town 0, odd edges -> town 1.
    let graph = SimpleRoadGraph::ring(16, 2);
    let mut society =
        SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 80_000, 500));

    // Ambient chatter first (lower IDs) plus an unrelated town-1 alert for isolation.
    let rumor_id = society
        .media
        .broadcast(0, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "whisper by the pier")
        .expect("town 0 rumor broadcast must succeed");
    let ad_id = society
        .media
        .broadcast(0, MemeKind::ProductAd, OutletKind::Tv, u32::MAX, "MegaCola summer sale")
        .expect("town 0 product ad broadcast must succeed");
    let town1_alert = society
        .report_incident(&graph, HostIncident::Fire { edge: 1, severity_u8: 3 }, None)
        .expect("town 1 fire incident on valid edge 1 must succeed")
        .1
        .expect("town 1 fire incident must emit media alert");

    // All four physical incident classes into town 0.
    let crash_id = society
        .report_incident(&graph, HostIncident::Crash { edge: 0, driver: 7, severity_u8: 3 }, None)
        .expect("town 0 crash incident on valid edge 0 must succeed")
        .1
        .expect("town 0 crash incident must emit traffic alert");
    let block_id = society
        .report_incident(&graph, HostIncident::RoadBlock { edge: 2, severity_u8: 2 }, None)
        .expect("town 0 road block incident on valid edge 2 must succeed")
        .1
        .expect("town 0 road block incident must emit traffic alert");
    let supply_id = society
        .report_incident(
            &graph,
            HostIncident::SupplyShortage { town: 0, depot_edge: 4, deficit_units: 35 },
            None,
        )
        .expect("town 0 supply shortage incident on valid edge 4 must succeed")
        .1
        .expect("town 0 supply shortage incident must emit supply alert");
    let fire_id = society
        .report_incident(&graph, HostIncident::Fire { edge: 6, severity_u8: 3 }, None)
        .expect("town 0 fire incident on valid edge 6 must succeed")
        .1
        .expect("town 0 fire incident must emit news alert");

    let mut ring = AcousticRing::new();
    let n = society.collect_acoustics(0, &mut ring);
    assert_eq!(n, 6);
    assert_eq!(ring.len(), 6);
    assert!(ring.has_barge_in());
    assert!(
        ring.as_slice().iter().all(|p| p.town == 0 && p.meme_id != town1_alert),
        "town 1 alerts must never leak into town 0 acoustics"
    );

    // Priority order: 4 live barge_in alerts (newest ID first) -> ProductAd (45m) -> Rumor (8m).
    let ids: Vec<u32> = ring.as_slice().iter().map(|p| p.meme_id).collect();
    assert_eq!(ids, vec![fire_id, supply_id, block_id, crash_id, ad_id, rumor_id]);
    for pkt in &ring.as_slice()[..4] {
        assert!(pkt.barge_in);
        assert_eq!(pkt.effort_code, 2);
        assert_eq!(pkt.range_m, 90.0);
        assert!(pkt.viseme_hints.iter().all(|&v| v <= 14));
    }
    assert!(!ring.as_slice()[4].barge_in);
    assert_eq!(ring.as_slice()[4].range_m, 45.0);
    assert!(!ring.as_slice()[5].barge_in);
    assert_eq!(ring.as_slice()[5].range_m, 8.0);

    // Debunking negative News (Fire) suppresses barge_in and drops it strictly behind live alerts.
    assert!(society.media.apply_reality_check(fire_id, 1.0));
    assert_eq!(society.collect_acoustics(0, &mut ring), 6);
    let debunked_ids: Vec<u32> = ring.as_slice().iter().map(|p| p.meme_id).collect();
    assert_eq!(debunked_ids, vec![supply_id, block_id, crash_id, fire_id, ad_id, rumor_id]);
    assert!(ring.as_slice()[0].barge_in);
    assert!(ring.as_slice()[1].barge_in);
    assert!(ring.as_slice()[2].barge_in);
    let fire_pkt = ring.as_slice()[3];
    assert_eq!(fire_pkt.meme_id, fire_id);
    assert!(!fire_pkt.barge_in, "debunked News must have barge_in == false");
    assert_eq!(fire_pkt.range_m, 90.0);

    // Draining top 2 marks them seen and compacts remaining 4 in-place.
    let mut aired = Vec::new();
    let drained = ring.drain_up_to(2, |pkt| aired.push(pkt.meme_id));
    assert_eq!(drained, 2);
    assert_eq!(aired, vec![supply_id, block_id]);
    assert!(ring.was_seen(supply_id));
    assert!(ring.was_seen(block_id));
    assert!(!ring.was_seen(crash_id));
    assert_eq!(
        ring.as_slice().iter().map(|p| p.meme_id).collect::<Vec<_>>(),
        vec![crash_id, fire_id, ad_id, rumor_id]
    );
    assert!(ring.has_barge_in(), "crash_id is still live barge_in at head");

    // Next collect_acoustics skips already-aired IDs rather than re-airing them.
    assert_eq!(society.collect_acoustics(0, &mut ring), 4);
    assert_eq!(
        ring.as_slice().iter().map(|p| p.meme_id).collect::<Vec<_>>(),
        vec![crash_id, fire_id, ad_id, rumor_id]
    );

    // Newly mutated meme AND newly broadcast meme appear immediately in priority order.
    let mutated_ad_id = society
        .media
        .mutate(ad_id, "MegaCola roasted across town")
        .expect("mutating active product ad with distinct headline must succeed");
    let fresh_news_id = society
        .media
        .broadcast(0, MemeKind::News, OutletKind::Radio, 8, "Harbor siren test live")
        .expect("fresh town 0 harbor siren news broadcast must succeed");
    assert_eq!(society.collect_acoustics(0, &mut ring), 6);
    assert_eq!(
        ring.as_slice().iter().map(|p| p.meme_id).collect::<Vec<_>>(),
        vec![fresh_news_id, crash_id, fire_id, mutated_ad_id, ad_id, rumor_id]
    );

    // Snapshot read via emit_town_acoustics_fresh sees all 8 active memes while keeping seen_ids.
    assert_eq!(emit_town_acoustics_fresh(&society.media, 0, &mut ring), 8);
    assert_eq!(ring.as_slice()[0].meme_id, fresh_news_id);
    assert!(ring.was_seen(supply_id) && ring.was_seen(block_id));
    assert_eq!(emit_town_acoustics(&society.media, 0, &mut ring), 6);

    // reset_dedup clears history so previously aired alerts can re-air cleanly.
    ring.reset_dedup();
    assert!(ring.is_empty());
    assert!(!ring.was_seen(supply_id));
    assert!(!ring.was_seen(block_id));
    assert_eq!(society.collect_acoustics(0, &mut ring), 8);
    let all_ids: Vec<u32> = ring.as_slice().iter().map(|p| p.meme_id).collect();
    assert_eq!(
        all_ids,
        vec![fresh_news_id, supply_id, block_id, crash_id, fire_id, mutated_ad_id, ad_id, rumor_id]
    );
}

#[test]
fn ring_saturation_priority_eviction_sanitization_and_dedup_wrap() {
    let graph = SimpleRoadGraph::ring(32, 1);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(0, 0, 0, 0));

    // Saturate town 0 with 32 breaking interrupts (IDs 1..=32).
    for i in 0..ACOUSTIC_RING_CAP {
        let id = society
            .media
            .broadcast(0, MemeKind::TrafficAlert, OutletKind::Radio, i as u32, format!("Alert {i}"))
            .expect("saturating ring with 32 unique traffic alerts must succeed");
        assert_eq!(id as usize, i + 1);
    }
    // TownMedia itself also rejects a rumor when full of interrupts.
    assert!(
        society
            .media
            .broadcast(0, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "ignored rumor")
            .is_none()
    );

    let mut ring = AcousticRing::new();
    assert_eq!(society.collect_acoustics(0, &mut ring), ACOUSTIC_RING_CAP);
    assert!(ring.has_barge_in());
    assert_eq!(ring.as_slice()[0].meme_id, 32);
    assert_eq!(ring.as_slice()[ACOUSTIC_RING_CAP - 1].meme_id, 1);

    // Extra rumor cannot evict any live alert from a saturated ring.
    let rumor_pkt = AcousticBroadcast {
        meme_id: 999,
        town: 0,
        effort_code: 0,
        barge_in: false,
        range_m: 8.0,
        ..AcousticBroadcast::default()
    };
    assert!(!ring.push_prioritized(rumor_pkt));
    assert_eq!(ring.len(), ACOUSTIC_RING_CAP);
    assert!(ring.as_slice().iter().all(|p| p.barge_in));

    // Debunked 90m alert also cannot displace live barge_in alerts.
    let debunked_pkt = AcousticBroadcast {
        meme_id: 1_000,
        town: 0,
        effort_code: 2,
        barge_in: false,
        range_m: 90.0,
        ..AcousticBroadcast::default()
    };
    assert!(!ring.push_prioritized(debunked_pkt));

    // Newer live barge_in alert inserts at head and evicts lowest-priority tail (id=1).
    let newer_alert = AcousticBroadcast {
        meme_id: 500,
        town: 0,
        effort_code: 2,
        barge_in: true,
        range_m: 90.0,
        ..AcousticBroadcast::default()
    };
    assert!(ring.push_prioritized(newer_alert));
    assert_eq!(ring.len(), ACOUSTIC_RING_CAP);
    assert_eq!(ring.as_slice()[0].meme_id, 500);
    assert_eq!(ring.as_slice()[ACOUSTIC_RING_CAP - 1].meme_id, 2);

    // Older live alert (id=1 < tail id=2) is strictly lower priority -> rejected.
    let older_alert = AcousticBroadcast {
        meme_id: 1,
        town: 0,
        effort_code: 2,
        barge_in: true,
        range_m: 90.0,
        ..AcousticBroadcast::default()
    };
    assert!(!ring.push_prioritized(older_alert));

    // Equal-priority tail replacement returns true (false only for strictly higher-priority ring).
    let equal_tail = AcousticBroadcast {
        meme_id: 2,
        town: 0,
        effort_code: 2,
        barge_in: true,
        range_m: 90.0,
        headline_len: 0,
        ..AcousticBroadcast::default()
    };
    assert!(ring.push_prioritized(equal_tail));

    // Non-finite range_m (NaN / +inf) must never jump ahead of finite packets.
    let mut nan_ring = AcousticRing::new();
    let finite_rumor = AcousticBroadcast {
        meme_id: 1,
        range_m: 8.0,
        ..AcousticBroadcast::default()
    };
    let nan_pkt = AcousticBroadcast {
        meme_id: 99,
        range_m: f32::NAN,
        ..AcousticBroadcast::default()
    };
    let inf_pkt = AcousticBroadcast {
        meme_id: 100,
        range_m: f32::INFINITY,
        ..AcousticBroadcast::default()
    };
    assert!(nan_ring.push_prioritized(nan_pkt));
    assert!(nan_ring.push_prioritized(inf_pkt));
    assert!(nan_ring.push_prioritized(finite_rumor));
    assert_eq!(nan_ring.as_slice()[0].meme_id, 1);

    // drain_up_to boundary cases: 0 is no-op, > len drains everything cleanly.
    assert_eq!(nan_ring.drain_up_to(0, |_| panic!("must not fire")), 0);
    assert_eq!(nan_ring.len(), 3);
    assert_eq!(nan_ring.drain_up_to(99, |_| {}), 3);
    assert!(nan_ring.is_empty());
    assert!(!nan_ring.has_barge_in());

    // Dedup ring ignores 0, deduplicates repeats, and wraps cleanly at 64 entries.
    let mut dedup = AcousticRing::new();
    dedup.mark_seen(0);
    assert!(!dedup.was_seen(0));
    dedup.mark_seen(7);
    for _ in 0..100 {
        dedup.mark_seen(42);
    }
    assert!(dedup.was_seen(7), "repeated mark_seen(42) must not evict older IDs");
    assert!(dedup.was_seen(42));

    dedup.reset_dedup();
    for id in 1..=64u32 {
        dedup.mark_seen(id);
    }
    for id in 1..=64u32 {
        assert!(dedup.was_seen(id));
    }
    dedup.mark_seen(65);
    assert!(!dedup.was_seen(1), "65th distinct ID must evict oldest slot");
    for id in 2..=65u32 {
        assert!(dedup.was_seen(id));
    }
}

#[test]
fn bench_collect_acoustics_32_memes_1000_refreshes_under_2us() {
    let graph = SimpleRoadGraph::ring(32, 1);
    let mut society =
        SocietyState::new(&graph, SupplyLedger::new(200_000, 100_000, 150_000, 1_000));

    // Populate a realistic 32-meme town mixing all incident alerts, debunked news, ads, culture, rumors.
    let _ = society
        .report_incident(&graph, HostIncident::Crash { edge: 0, driver: 1, severity_u8: 3 }, None)
        .expect("benchmark crash incident on valid edge 0 must succeed");
    let _ = society
        .report_incident(&graph, HostIncident::RoadBlock { edge: 1, severity_u8: 2 }, None)
        .expect("benchmark road block incident on valid edge 1 must succeed");
    let _ = society
        .report_incident(
            &graph,
            HostIncident::SupplyShortage { town: 0, depot_edge: 2, deficit_units: 20 },
            None,
        )
        .expect("benchmark supply shortage incident on valid edge 2 must succeed");
    let fire_id = society
        .report_incident(&graph, HostIncident::Fire { edge: 3, severity_u8: 3 }, None)
        .expect("benchmark fire incident on valid edge 3 must succeed")
        .1
        .expect("benchmark fire incident must emit news alert");
    assert!(society.media.apply_reality_check(fire_id, 1.0));

    for i in 4..MAX_ACTIVE_MEMES {
        let (kind, outlet) = match i % 6 {
            0 => (MemeKind::News, OutletKind::Tv),
            1 => (MemeKind::TrafficAlert, OutletKind::Radio),
            2 => (MemeKind::SupplyAlert, OutletKind::Radio),
            3 => (MemeKind::ProductAd, OutletKind::Ad),
            4 => (MemeKind::Rumor, OutletKind::Eristagram),
            _ => (MemeKind::Cultural, OutletKind::Newspaper),
        };
        let id = society
            .media
            .broadcast(0, kind, outlet, i as u32, format!("Town bulletin #{i} — avenue status"))
            .expect("benchmark bulletin broadcast up to MAX_ACTIVE_MEMES must succeed");
        if i == 12 {
            assert!(society.media.apply_reality_check(id, 1.0));
        }
    }
    assert_eq!(society.media.active_in(0).len(), MAX_ACTIVE_MEMES);

    let mut ring = AcousticRing::new();
    for _ in 0..64 {
        let n = black_box(society.collect_acoustics(black_box(0), &mut ring));
        assert_eq!(n, MAX_ACTIVE_MEMES);
    }

    let mut times_us = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let t0 = Instant::now();
        let n = black_box(society.collect_acoustics(black_box(0), &mut ring));
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(ring.as_slice());
        assert_eq!(n, MAX_ACTIVE_MEMES);
    }

    times_us.sort_by(f64::total_cmp);
    let p50 = times_us[times_us.len() / 2];
    let p99 = times_us[(times_us.len() * 99) / 100];
    assert!(ring.has_barge_in());
    println!(
        "AcousticRing 32-meme collect_acoustics (1000x): p50={p50:.3}us p99={p99:.3}us | ring={}B",
        std::mem::size_of::<AcousticRing>()
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            p99 < 2.0,
            "AcousticRing collect_acoustics p99={p99:.3}us exceeded 2.0us release budget"
        );
    }
}
