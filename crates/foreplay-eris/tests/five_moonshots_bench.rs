// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Falsification micro-benchmarks & edge-case tests for all 5 `/moonshot` bets.

use foreplay_eris::society::cartridge::{
    MAX_CARTRIDGE_EDGES, eris_cartridge_checksum, eris_cartridge_free, eris_cartridge_new,
    eris_cartridge_report_crash, eris_cartridge_step_hour, eris_culture_eval_8,
};
use foreplay_eris::society::{
    AcousticBroadcast, CausalLedger, CultureField, HostIncident, LedgerEntry, MAX_ACTIVE_MEMES,
    MemeKind, OutletKind, PersonaTraits, RareEvent, RareEventKind, SimpleRoadGraph, SocietyState,
    SupplyLedger, TimeCrystalCity, TimeCrystalQuarter, TownMedia,
};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn moonshot_1_time_crystal_10m_people_and_exact_edges() {
    assert_eq!(std::mem::size_of::<TimeCrystalQuarter>(), 80);
    // Exact equivalence: step_days(30) == 30 × step_days(1) even with unsorted events.
    let events = [
        RareEvent { day: 15, kind: RareEventKind::Birth },
        RareEvent { day: 3, kind: RareEventKind::MajorCrash },
        RareEvent { day: 7, kind: RareEventKind::Shortage { units: 50 } },
    ];
    let mut bulk = TimeCrystalQuarter::new(0, 2_500, 5_000, 520, 300_000, 237_500, 12_500_000, 62_500_000);
    let mut single = bulk;
    bulk.fast_forward(30, &events);
    for _ in 0..30 {
        single.fast_forward(1, &events);
    }
    assert_eq!(bulk, single, "fast_forward(30) must match 30 x fast_forward(1)");
    assert_eq!(bulk.delta_cents(), 0);

    // Edge cases: days=0, day=u32::MAX, massive deficit with u128 food math, huge pop_per_quarter.
    bulk.fast_forward(0, &events);
    let mut maxed = TimeCrystalQuarter::new(0, 1_000, 100, 0, 1_000, 500, 10_000, 10_000);
    maxed.day = u32::MAX;
    maxed.fast_forward(100, &[]);
    assert_eq!(maxed.households_cents, 10_000, "no flow when day saturated at u32::MAX");
    let mut starve = TimeCrystalQuarter::new(0, u32::MAX, 10, 0, 0, 0, 0, 0);
    starve.fast_forward(100_000, &[]);
    assert_eq!(starve.food_stock, 0);
    assert_eq!(
        starve.shortages, 100_000,
        "u128 food math must count exact deficit days on saturation"
    );
    let mut bulk_starve = TimeCrystalQuarter::new(0, 5, 10, 0, 0, 0, 0, 0);
    let mut single_starve = bulk_starve;
    bulk_starve.fast_forward(30, &[]);
    for _ in 0..30 {
        single_starve.fast_forward(1, &[]);
    }
    assert_eq!(bulk_starve, single_starve, "starving fast_forward(30) == 30 x step(1)");
    assert_eq!(bulk_starve.shortages, 20);
    let huge = TimeCrystalCity::metropolis(1, u32::MAX);
    assert_eq!(huge.total_delta_cents(), 0);

    // 4,000 quarters × 2,500 people = 10,000,000 residents on 1 CPU core.
    let mut city = TimeCrystalCity::metropolis(4_000, 2_500);
    assert_eq!(city.total_population(), 10_000_000);
    let mut times_ms = Vec::with_capacity(30);
    for _ in 0..30 {
        let t0 = Instant::now();
        city.step_days(1, &events);
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    black_box(&city);
    times_ms.sort_by(f64::total_cmp);
    let p50 = times_ms[times_ms.len() / 2];
    let p99 = times_ms[(times_ms.len() * 99) / 100];
    assert_eq!(city.total_delta_cents(), 0);
    println!(
        "M1 TimeCrystal 10M people (4k quarters, 1 core): p50={p50:.3}ms/day p99={p99:.3}ms/day delta=0c"
    );
    if cfg!(not(debug_assertions)) {
        assert!(p99 < 500.0, "M1 kill criterion breached: p99={p99:.3}ms > 500ms");
    }
}

#[test]
fn moonshot_2_reversible_causal_ledger() {
    assert_eq!(std::mem::size_of::<LedgerEntry>(), 32);
    let mut ledger = CausalLedger::new(vec![100; 64]);
    assert!(!ledger.apply(0, 999, 0, 1), "OOB slot rejected");
    let mut checkpoint = 0u64;
    for i in 0..10_000u32 {
        assert!(ledger.apply(i, (i % 64) as usize, i % 4, i64::from(i) * 3));
        if i == 2_499 {
            checkpoint = ledger.checksum();
        }
    }
    let full_hash = ledger.checksum();
    assert_eq!(ledger.rewind_to(999_999), 0, "rewinding past tip is a no-op");
    let mut fork = ledger.fork_at(2_500);
    assert_eq!(fork.checksum(), checkpoint);
    assert!(fork.apply(99_999, 0, 7, -42_000));
    assert_ne!(fork.checksum(), full_hash);

    let t0 = Instant::now();
    let undone = ledger.rewind_to(2_500);
    let rewind_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(undone, 7_500);
    assert_eq!(ledger.checksum(), checkpoint);
    assert_eq!(ledger.rewind_to(0), 2_500);
    assert_eq!(ledger.tick(), 0);
    assert!(ledger.state().iter().all(|&v| v == 100));
    println!("M2 CausalLedger rewind(7500 entries): {rewind_us:.1}us | entry=32B");
    if cfg!(not(debug_assertions)) {
        assert!(rewind_us < 2_000.0, "M2 kill criterion breached: rewind={rewind_us:.1}us");
    }
}

#[test]
fn moonshot_3_culture_field_100k_npcs() {
    assert_eq!(std::mem::size_of::<CultureField>(), 32);
    // Negative-sentiment ad must never flip positive for a max-skeptic.
    let mut neg_media = TownMedia::new();
    let neg_ad = neg_media.broadcast(0, MemeKind::ProductAd, OutletKind::Tv, u32::MAX, "scam cola").unwrap();
    neg_media.apply_reality_check(neg_ad, 1.0);
    neg_media.repeat_broadcast(neg_ad, 12);
    let skep = PersonaTraits { skepticism: 255, social: 0, status: 0, impulsive: 0, town: 0, salt: 0 };
    let neg_field = CultureField::from_memes(neg_media.active_in(0));
    let neg_score = neg_field.eval(&CultureField::npc_weights(skep));
    assert!(neg_score <= 0.0, "negative ad must not attract max-skeptic: {neg_score}");

    // NaN/inf and extreme-finite (1e38) immunity.
    let nan_field = CultureField { axes: [f32::NAN, f32::INFINITY, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0] };
    let safe_v = nan_field.eval(&[1.0; 8]);
    assert!(safe_v.is_finite() && (-1.0..=1.0).contains(&safe_v));
    let huge_field = CultureField { axes: [1e38; 8] };
    let huge_v = huge_field.eval(&[1e38; 8]);
    assert_eq!(huge_v, 1.0, "f64 accumulation prevents 1e38 inf/inf NaN");

    // Fair benchmark: 100k NPCs on 8-axis dot product vs direct slice scan over 32 memes.
    let mut media = TownMedia::new();
    for i in 0..MAX_ACTIVE_MEMES {
        let kind = match i % 6 {
            0 => MemeKind::News,
            1 => MemeKind::TrafficAlert,
            2 => MemeKind::SupplyAlert,
            3 => MemeKind::ProductAd,
            4 => MemeKind::Rumor,
            _ => MemeKind::Cultural,
        };
        let id = media.broadcast(0, kind, OutletKind::Radio, i as u32, format!("meme {i}")).unwrap();
        if i % 5 == 0 {
            media.apply_reality_check(id, 0.8);
        }
    }
    let memes = media.active_in(0);
    let field = CultureField::from_memes(memes);
    let weights: Vec<[f32; 8]> = (0..100_000u32)
        .map(|id| CultureField::npc_weights(PersonaTraits::from_resident(id, 0)))
        .collect();

    let t_fast = Instant::now();
    let mut fast_scores = Vec::with_capacity(100_000);
    for w in &weights {
        fast_scores.push(black_box(field.eval(w)));
    }
    let fast_ns = t_fast.elapsed().as_secs_f64() * 1e9 / 100_000.0;

    // Fair naive baseline: direct slice loop with pre-fetched basis vectors (no BTreeMap lookup).
    let raw_sent: Vec<(MemeKind, f32)> = memes.iter().map(|m| (m.kind, m.sentiment)).collect();
    let t_naive = Instant::now();
    let mut naive_scores = Vec::with_capacity(100_000);
    for w in &weights {
        let mut s = 0.0_f32;
        for &(k, sent) in &raw_sent {
            let b = foreplay_eris::society::basis_for_kind(k);
            let mut dot = 0.0_f32;
            for j in 0..8 {
                dot += b[j] * w[j];
            }
            s += dot * sent;
        }
        naive_scores.push(black_box(s / raw_sent.len() as f32));
    }
    let naive_ns = t_naive.elapsed().as_secs_f64() * 1e9 / 100_000.0;

    let n = fast_scores.len() as f64;
    let mx: f64 = fast_scores.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my: f64 = naive_scores.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for (&x, &y) in fast_scores.iter().zip(&naive_scores) {
        let (dx, dy) = (x as f64 - mx, y as f64 - my);
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let r = cov / (vx * vy).sqrt().max(1e-12);
    assert!(r > 0.95, "CultureField correlation collapsed: r={r:.4}");
    println!(
        "M3 CultureField 100k NPCs: fast={fast_ns:.2}ns/npc vs fair32={naive_ns:.2}ns/npc ({:.1}x) | pearson_r={r:.4}",
        naive_ns / fast_ns.max(1e-6)
    );
}

#[test]
fn moonshot_4_acoustic_gossip_packets() {
    let mut media = TownMedia::new();
    let crash = media.broadcast(0, MemeKind::TrafficAlert, OutletKind::Radio, 4, "Crash on edge 4 — café detour!").unwrap();
    let rumor = media.broadcast(0, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "whisper").unwrap();
    let debunked = media.broadcast(0, MemeKind::News, OutletKind::Tv, 1, "debunked hoax").unwrap();
    media.apply_reality_check(debunked, 1.0);
    let long_utf8 = media.broadcast(0, MemeKind::Cultural, OutletKind::Tv, u32::MAX, "é".repeat(60)).unwrap();

    let c_meme = media.active_in(0).iter().find(|m| m.id == crash).unwrap();
    let r_meme = media.active_in(0).iter().find(|m| m.id == rumor).unwrap();
    let d_meme = media.active_in(0).iter().find(|m| m.id == debunked).unwrap();
    let u_meme = media.active_in(0).iter().find(|m| m.id == long_utf8).unwrap();

    let mut times = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let t0 = Instant::now();
        let pkt = black_box(AcousticBroadcast::from_meme(c_meme));
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(pkt);
    }
    let c_pkt = AcousticBroadcast::from_meme(c_meme);
    let r_pkt = AcousticBroadcast::from_meme(r_meme);
    let d_pkt = AcousticBroadcast::from_meme(d_meme);
    let mut u_pkt = AcousticBroadcast::from_meme(u_meme);
    assert!(c_pkt.barge_in && c_pkt.effort_code == 2 && c_pkt.range_m == 90.0);
    assert!(!r_pkt.barge_in && r_pkt.effort_code == 0 && r_pkt.range_m == 8.0);
    assert!(!d_pkt.barge_in, "debunked negative alert must not barge in");
    assert!(c_pkt.viseme_hints.iter().all(|&v| v <= 14));
    assert!(u_pkt.headline().len() <= 96);
    u_pkt.headline_len = 255; // must not panic on mutated len
    assert!(u_pkt.headline().len() <= 96);

    times.sort_by(f64::total_cmp);
    println!(
        "M4 AcousticGossip packet: p50={:.3}us p99={:.3}us | size={}B",
        times[times.len() / 2],
        times[(times.len() * 99) / 100],
        std::mem::size_of::<AcousticBroadcast>()
    );
}

#[test]
fn moonshot_5_c_abi_cartridge_parity() {
    assert!(eris_cartridge_new(0, 1, 0, 0, 0, 0).is_null());
    assert!(eris_cartridge_new(MAX_CARTRIDGE_EDGES + 1, 1, 0, 0, 0, 0).is_null());
    let dummy = [1.0_f32; 8];
    // SAFETY: Null pointers and valid overlapping slices are handled safely by the ABI contract.
    unsafe {
        assert_eq!(eris_cartridge_step_hour(std::ptr::null_mut()), 0);
        assert_eq!(eris_cartridge_report_crash(std::ptr::null_mut(), 0, 0, 1), 0);
        assert_eq!(eris_cartridge_checksum(std::ptr::null()), 0);
        assert_eq!(eris_culture_eval_8(std::ptr::null(), dummy.as_ptr()), 0.0);
        assert_eq!(eris_culture_eval_8(dummy.as_ptr(), std::ptr::null()), 0.0);
        assert!((eris_culture_eval_8(dummy.as_ptr(), dummy.as_ptr()) - 1.0).abs() < 1e-6);
        let nan_arr = [f32::NAN; 8];
        assert_eq!(eris_culture_eval_8(nan_arr.as_ptr(), dummy.as_ptr()), 0.0);
        eris_cartridge_free(std::ptr::null_mut());
    }

    let graph = SimpleRoadGraph::ring(32, 4);
    let mut native = SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 80_000, 500));
    let (native_inc, _) = native.report_incident(&graph, HostIncident::Crash { edge: 7, driver: 3, severity_u8: 3 }, None).unwrap();
    for _ in 0..5 {
        native.step_hour(&graph);
    }

    let ptr = eris_cartridge_new(32, 4, 100_000, 50_000, 80_000, 500);
    assert!(!ptr.is_null());
    // SAFETY: `ptr` was just allocated by `eris_cartridge_new` and is uniquely owned here.
    let (inc, oob_inc, c_hash) = unsafe {
        let oob_inc = eris_cartridge_report_crash(ptr, 999, 3, 255);
        let inc = eris_cartridge_report_crash(ptr, 7, 3, 3);
        for _ in 0..5 {
            assert_eq!(eris_cartridge_step_hour(ptr), 1);
        }
        let h = eris_cartridge_checksum(ptr);
        eris_cartridge_free(ptr);
        (inc, oob_inc, h)
    };
    assert_eq!(oob_inc, 0, "OOB crash edge must return 0");
    assert_eq!(inc, native_inc, "exact incident ID parity");
    assert_eq!(c_hash, native.state_checksum(), "C-ABI cartridge must match native Rust bit-for-bit");
    println!("M5 C-ABI cartridge: exact parity inc={inc} checksum=0x{c_hash:016x}");
}
