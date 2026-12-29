// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Closed-loop inverse-square acoustic physics & [`CrowdAcousticProfile`] tests
//! connecting [`SocietyState`] media/congestion climate to [`AcousticBroadcast`]
//! audibility and [`AcousticRing::filter_audible`].

#![forbid(unsafe_code)]

use foreplay_eris::acoustic::{
    ALERT_AUDIBILITY_THRESHOLD, CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, SHOUT_DB_SPL,
    SUNG_DB_SPL, WALL_OCCLUSION_DB, WHISPER_DB_SPL,
};
use foreplay_eris::society::acoustic_gossip::ACOUSTIC_RING_CAP;
use foreplay_eris::society::{
    AcousticBroadcast, AcousticRing, CrowdAcousticProfile, DualCultureField, HostIncident,
    MemeKind, OutletKind, SimpleRoadGraph, SocietyState, SupplyLedger, town_crowd_acoustic_profile,
};

#[test]
fn crowd_acoustic_profile_layout_defaults_and_effort_mapping() {
    assert_eq!(std::mem::size_of::<CrowdAcousticProfile>(), 32);
    assert_eq!(std::mem::align_of::<CrowdAcousticProfile>(), 4);
    assert_eq!(std::mem::size_of::<AcousticBroadcast>(), 120);

    let def = CrowdAcousticProfile::default();
    assert_eq!(def.total_people, 0);
    assert_eq!(def.happy, 0.0);
    assert_eq!(def.angry, 0.0);
    assert_eq!(def.panic, 0.0);
    assert_eq!(def.mourn, 0.0);
    assert_eq!(def.density, 0.0);
    assert_eq!(def.distance_m, 0.0);
    assert_eq!(def.ambient_db_spl, 0.0);

    let empty = town_crowd_acoustic_profile(&DualCultureField::default(), 0.0, 0, 0, 10.0);
    assert_eq!(empty.total_people, 0);
    assert_eq!(empty.happy, 0.0);
    assert_eq!(empty.angry, 0.0);
    assert_eq!(empty.panic, 0.0);
    assert_eq!(empty.mourn, 0.0);
    assert_eq!(empty.density, 0.0);
    assert_eq!(empty.distance_m, 10.0);
    assert_eq!(empty.ambient_db_spl, DEFAULT_AMBIENT_DB);

    let cases = [
        (0u8, WHISPER_DB_SPL),
        (1, CONVERSATION_DB_SPL),
        (2, SHOUT_DB_SPL),
        (3, SUNG_DB_SPL),
        (4, CONVERSATION_DB_SPL),
        (255, CONVERSATION_DB_SPL),
    ];
    for (effort_code, expected_db) in cases {
        let pkt = AcousticBroadcast {
            effort_code,
            ..AcousticBroadcast::default()
        };
        assert_eq!(pkt.db_spl_1m(), expected_db);
    }
}

#[test]
fn calm_town_hears_close_whisper_while_panicking_plaza_masks_rumor_and_passes_shouts() {
    // 8 edges across 2 towns: town 0 = edges 0,2,4,6; town 1 = edges 1,3,5,7.
    let graph = SimpleRoadGraph::ring(8, 2);
    let mut society =
        SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 80_000, 500));

    // Calm empty town 1 sits at the 38 dB ambient floor.
    let calm_profile = society.town_acoustic_profile(&graph, 1, 0, 10.0);
    assert!(
        (calm_profile.ambient_db_spl - DEFAULT_AMBIENT_DB).abs() < 1e-5,
        "calm empty town should sit at DEFAULT_AMBIENT_DB (38 dB), got {}",
        calm_profile.ambient_db_spl
    );

    // Stage a whispered rumor (40 dB) and conversational product ad (62 dB) in town 0.
    let Some(rumor_id) = society.media.broadcast(
        0,
        MemeKind::Rumor,
        OutletKind::Eristagram,
        u32::MAX,
        "hushed rumor near the fountain",
    ) else {
        panic!("broadcasting rumor into empty town 0 must succeed");
    };
    let Some(ad_id) = society.media.broadcast(
        0,
        MemeKind::ProductAd,
        OutletKind::Tv,
        u32::MAX,
        "Harbor espresso half price",
    ) else {
        panic!("broadcasting product ad into town 0 must succeed");
    };

    let mut calm_ring = AcousticRing::new();
    assert_eq!(society.collect_acoustics(0, &mut calm_ring), 2);
    let Some(whisper_pkt) = calm_ring.as_slice().iter().copied().find(|p| p.meme_id == rumor_id)
    else {
        panic!("rumor packet must be staged in calm_ring");
    };
    assert_eq!(whisper_pkt.effort_code, 0);
    assert_eq!(whisper_pkt.db_spl_1m(), WHISPER_DB_SPL);

    // In calm 38 dB ambient, a close 1 m whisper is audible (SNR = +2 dB) and decays out by 10 m.
    assert!(
        whisper_pkt.audibility_at(1.0, false, calm_profile.ambient_db_spl) > 0.0,
        "close 1 m whisper must be heard in calm 38 dB town"
    );
    assert!(
        whisper_pkt.effective_range_m(false, calm_profile.ambient_db_spl) > 1.0,
        "whisper hearing range in calm town must exceed 1 m"
    );
    assert_eq!(
        whisper_pkt.audibility_at(10.0, false, calm_profile.ambient_db_spl),
        0.0
    );

    // Escalate town 0 with severe Crash + Fire incidents (congested roads + 2 live barge_in alerts).
    let Some((_, Some(crash_id))) = society.report_incident(
        &graph,
        HostIncident::Crash {
            edge: 0,
            driver: 11,
            severity_u8: 3,
        },
        None,
    ) else {
        panic!("crash incident on edge 0 must emit a traffic alert meme");
    };
    let Some((_, Some(fire_id))) = society.report_incident(
        &graph,
        HostIncident::Fire {
            edge: 2,
            severity_u8: 3,
        },
        None,
    ) else {
        panic!("fire incident on edge 2 must emit a breaking news meme");
    };

    // 500-person congested/panicking plaza at 10 m raises ambient noise into 55..82 dB.
    let plaza_10m = society.town_acoustic_profile(&graph, 0, 500, 10.0);
    assert_eq!(plaza_10m.total_people, 500);
    assert_eq!(plaza_10m.distance_m, 10.0);
    assert!(
        (55.0..=82.0).contains(&plaza_10m.ambient_db_spl),
        "expected panicking 500-person plaza at 10 m in 55..=82 dB, got {}",
        plaza_10m.ambient_db_spl
    );
    assert!(plaza_10m.panic > 0.5, "panic should spike under crash+fire: {plaza_10m:?}");
    assert!(plaza_10m.angry > 0.1, "congestion should elevate angry: {plaza_10m:?}");
    assert!(plaza_10m.density > 0.4, "500-person congested plaza density should exceed 0.4");

    // Monotonic inverse-square decay with distance: 1 m > 10 m > 500 m (decays back to 38 dB).
    let plaza_1m = society.town_acoustic_profile(&graph, 0, 500, 1.0);
    let plaza_500m = society.town_acoustic_profile(&graph, 0, 500, 500.0);
    assert!(
        plaza_1m.ambient_db_spl > plaza_10m.ambient_db_spl,
        "1 m ({}) must be louder than 10 m ({})",
        plaza_1m.ambient_db_spl,
        plaza_10m.ambient_db_spl
    );
    assert!(
        plaza_10m.ambient_db_spl > plaza_500m.ambient_db_spl,
        "10 m ({}) must be louder than 500 m ({})",
        plaza_10m.ambient_db_spl,
        plaza_500m.ambient_db_spl
    );
    assert!(
        (plaza_500m.ambient_db_spl - DEFAULT_AMBIENT_DB).abs() < 5.0,
        "500 m distant plaza must decay back toward DEFAULT_AMBIENT_DB, got {}",
        plaza_500m.ambient_db_spl
    );

    // Collect all 4 town-0 packets (Fire, Crash, ProductAd, Rumor) and filter against plaza ambient.
    let mut ring = AcousticRing::new();
    assert_eq!(society.collect_acoustics(0, &mut ring), 4);

    // Whisper (40 dB) and Conversational ad (62 dB) are completely masked by the ~70 dB plaza,
    // while Shouting alerts (88 dB) at 2 m still exceed ALERT_AUDIBILITY_THRESHOLD and survive!
    assert_eq!(whisper_pkt.audibility_at(1.0, false, plaza_10m.ambient_db_spl), 0.0);
    assert_eq!(whisper_pkt.effective_range_m(false, plaza_10m.ambient_db_spl), 0.0);
    assert!(!whisper_pkt.alerts_listener_at(1.0, false, plaza_10m.ambient_db_spl));

    let mut audible = AcousticRing::new();
    let kept = ring.filter_audible(2.0, false, plaza_10m.ambient_db_spl, &mut audible);
    assert_eq!(kept, 2, "only the 2 shouting alerts should pierce the loud plaza at 2 m");
    assert_eq!(audible.len(), 2);
    assert!(audible.has_barge_in());
    let kept_ids: Vec<u32> = audible.as_slice().iter().map(|p| p.meme_id).collect();
    assert_eq!(kept_ids, vec![fire_id, crash_id]);
    assert!(!kept_ids.contains(&rumor_id));
    assert!(!kept_ids.contains(&ad_id));
    for pkt in audible.as_slice() {
        assert_eq!(pkt.effort_code, 2);
        assert!(pkt.alerts_listener_at(2.0, false, plaza_10m.ambient_db_spl));
        assert!(
            pkt.audibility_at(2.0, false, plaza_10m.ambient_db_spl) >= ALERT_AUDIBILITY_THRESHOLD
        );
    }
}

#[test]
fn wall_occlusion_strictly_shrinks_effective_range_and_audibility() {
    let whisper = AcousticBroadcast {
        meme_id: 1,
        effort_code: 0,
        range_m: 8.0,
        ..AcousticBroadcast::default()
    };
    let conv = AcousticBroadcast {
        meme_id: 2,
        effort_code: 1,
        range_m: 45.0,
        ..AcousticBroadcast::default()
    };
    let shout = AcousticBroadcast {
        meme_id: 3,
        effort_code: 2,
        barge_in: true,
        range_m: 90.0,
        ..AcousticBroadcast::default()
    };
    let sung = AcousticBroadcast {
        meme_id: 4,
        effort_code: 3,
        range_m: 80.0,
        ..AcousticBroadcast::default()
    };

    // Whisper at 1 m in calm 38 dB ambient is audible open-air, zeroed behind an 18 dB wall.
    assert!(whisper.effective_range_m(false, DEFAULT_AMBIENT_DB) > 1.0);
    assert_eq!(whisper.effective_range_m(true, DEFAULT_AMBIENT_DB), 0.0);
    assert!(whisper.audibility_at(1.0, false, DEFAULT_AMBIENT_DB) > 0.0);
    assert_eq!(whisper.audibility_at(1.0, true, DEFAULT_AMBIENT_DB), 0.0);

    // For Conversational, Sung, and Shouting, wall occlusion strictly shrinks both range & audibility.
    let expected_ratio = 10.0_f32.powf(WALL_OCCLUSION_DB / 20.0);
    for (pkt, probe_d, check_exact_ratio) in [
        (conv, 5.0_f32, true),
        (sung, 15.0_f32, true),
        (shout, 20.0_f32, false), // open shout hits MAX_HEARING_RANGE_M (250 m) clamp
    ] {
        let range_open = pkt.effective_range_m(false, DEFAULT_AMBIENT_DB);
        let range_occ = pkt.effective_range_m(true, DEFAULT_AMBIENT_DB);
        assert!(
            range_occ < range_open,
            "occluded range ({range_occ}) must be strictly smaller than open ({range_open})"
        );
        if check_exact_ratio {
            let ratio = range_open / range_occ;
            assert!(
                (ratio - expected_ratio).abs() < 1e-3,
                "expected 10^(18/20)={expected_ratio:.4} range shrink, got {ratio:.4}"
            );
        }

        let aud_open = pkt.audibility_at(probe_d, false, DEFAULT_AMBIENT_DB);
        let aud_occ = pkt.audibility_at(probe_d, true, DEFAULT_AMBIENT_DB);
        assert!(
            aud_occ < aud_open,
            "occluded audibility ({aud_occ}) must be strictly smaller than open ({aud_open}) at {probe_d} m"
        );
    }

    // At 20 m in calm air, an unoccluded shout alerts (aud=1.0), while a wall drops it below 0.35.
    let mut ring = AcousticRing::new();
    assert!(ring.push_prioritized(shout));
    assert!(ring.push_prioritized(sung));
    assert!(ring.push_prioritized(conv));

    let mut open_out = AcousticRing::new();
    let mut occ_out = AcousticRing::new();
    assert_eq!(ring.filter_audible(20.0, false, DEFAULT_AMBIENT_DB, &mut open_out), 2);
    assert_eq!(ring.filter_audible(20.0, true, DEFAULT_AMBIENT_DB, &mut occ_out), 0);
    assert!(occ_out.is_empty());
}

#[test]
fn nan_inf_and_extreme_inputs_stay_finite_and_clamped() {
    let poisoned = DualCultureField {
        channels: [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
        ],
    };

    for bad_cong in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, -0.0, 42.0] {
        for bad_dist in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.0, -0.0, 99_999.0] {
            for people in [0u32, 1, 500, u32::MAX] {
                let p = town_crowd_acoustic_profile(
                    &poisoned,
                    bad_cong,
                    u32::MAX,
                    people,
                    bad_dist,
                );
                assert!(p.happy.is_finite() && (0.0..=1.0).contains(&p.happy));
                assert!(p.angry.is_finite() && (0.0..=1.0).contains(&p.angry));
                assert!(p.panic.is_finite() && (0.0..=1.0).contains(&p.panic));
                assert!(p.mourn.is_finite() && (0.0..=1.0).contains(&p.mourn));
                assert!(p.density.is_finite() && (0.0..=1.0).contains(&p.density));
                assert!(p.distance_m.is_finite() && (0.0..=2_000.0).contains(&p.distance_m));
                if !bad_dist.is_finite() {
                    assert_eq!(
                        p.distance_m, 2_000.0,
                        "non-finite distance_m must sanitize to 2000.0 matching CrowdMoodHistogram"
                    );
                }
                assert!(
                    p.ambient_db_spl.is_finite()
                        && (DEFAULT_AMBIENT_DB..=82.0).contains(&p.ambient_db_spl),
                    "ambient_db_spl out of bounds: {}",
                    p.ambient_db_spl
                );
            }
        }
    }

    // Negative-zero channels produce canonical non-negative zeroes without NaN/neg-zero drift.
    let neg_zero_dual = DualCultureField {
        channels: [-0.0; 8],
    };
    let clean = town_crowd_acoustic_profile(&neg_zero_dual, -0.0, 0, 0, -0.0);
    assert_eq!(clean.mourn.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clean.distance_m.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clean.ambient_db_spl, DEFAULT_AMBIENT_DB);

    // Non-finite inputs to AcousticBroadcast physics and AcousticRing::filter_audible never leak.
    let shout = AcousticBroadcast {
        meme_id: 9,
        effort_code: 2,
        barge_in: true,
        range_m: 90.0,
        ..AcousticBroadcast::default()
    };
    let mut ring = AcousticRing::new();
    assert!(ring.push_prioritized(shout));
    let mut out = AcousticRing::new();
    assert!(out.push_prioritized(shout));

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(shout.effective_range_m(false, bad), 0.0);
        assert_eq!(shout.audibility_at(bad, false, DEFAULT_AMBIENT_DB), 0.0);
        assert_eq!(shout.audibility_at(2.0, false, bad), 0.0);
        assert!(!shout.alerts_listener_at(bad, false, DEFAULT_AMBIENT_DB));
        assert!(!shout.alerts_listener_at(2.0, false, bad));

        assert!(out.push_prioritized(shout));
        assert_eq!(ring.filter_audible(bad, false, DEFAULT_AMBIENT_DB, &mut out), 0);
        assert!(out.is_empty());

        assert!(out.push_prioritized(shout));
        assert_eq!(ring.filter_audible(2.0, false, bad, &mut out), 0);
        assert!(out.is_empty());
    }
}

#[test]
fn end_to_end_profile_collect_filter_preserve_checksum_and_saturated_ring_parity() {
    let graph = SimpleRoadGraph::ring(12, 2);
    let mut society =
        SocietyState::new(&graph, SupplyLedger::new(250_000, 120_000, 90_000, 800));

    let Some((_, Some(_crash_id))) = society.report_incident(
        &graph,
        HostIncident::Crash {
            edge: 0,
            driver: 4,
            severity_u8: 3,
        },
        None,
    ) else {
        panic!("crash incident on edge 0 must succeed");
    };
    let Some((_, Some(fire_id))) = society.report_incident(
        &graph,
        HostIncident::Fire {
            edge: 2,
            severity_u8: 3,
        },
        None,
    ) else {
        panic!("fire incident on edge 2 must succeed");
    };
    let Some(debunked_ad) = society.media.broadcast(
        0,
        MemeKind::ProductAd,
        OutletKind::Ad,
        u32::MAX,
        "Miracle tonic cures traffic",
    ) else {
        panic!("ad broadcast must succeed");
    };
    assert!(society.media.apply_reality_check(debunked_ad, 1.0));
    let Some(_rumor_id) = society.media.broadcast(
        0,
        MemeKind::Rumor,
        OutletKind::Eristagram,
        u32::MAX,
        "Back-alley shortcut open",
    ) else {
        panic!("rumor broadcast must succeed");
    };

    let checksum_before = society.state_checksum();

    let profile = society.town_acoustic_profile(&graph, 0, 500, 10.0);
    assert!(profile.mourn > 0.0, "backlash from debunked ad should elevate mourn");
    assert!(profile.angry > 0.0, "backlash + congestion should elevate angry");

    let mut ring = AcousticRing::new();
    let staged = society.collect_acoustics(0, &mut ring);
    assert_eq!(staged, 4);

    // Pre-populate out with a stale packet and a dedup marker to verify clear + dedup preservation.
    let mut filtered = AcousticRing::new();
    filtered.mark_seen(777);
    assert!(filtered.push_prioritized(AcousticBroadcast {
        meme_id: 9_999,
        effort_code: 0,
        range_m: 8.0,
        ..AcousticBroadcast::default()
    }));

    let kept = ring.filter_audible(2.0, false, profile.ambient_db_spl, &mut filtered);
    assert_eq!(kept, 2, "only the 2 breaking shouts must pass filter_audible at 2 m");
    assert_eq!(filtered.as_slice()[0].meme_id, fire_id);
    assert!(
        filtered.was_seen(777),
        "filter_audible must preserve out's seen_ids dedup history"
    );
    assert!(
        filtered.as_slice().iter().all(|p| p.meme_id != 9_999),
        "filter_audible must clear stale packets from out"
    );

    assert_eq!(
        society.state_checksum(),
        checksum_before,
        "town_acoustic_profile + collect_acoustics + filter_audible must leave SocietyState checksum 100% invariant"
    );

    // Saturated 32-packet mixed-effort ring (> 4 packets) verifies exact parity with per-packet
    // alerts_listener_at and priority-order preservation across all effort codes (0,1,2,3,4,255).
    let mut full = AcousticRing::new();
    let efforts = [0u8, 1, 2, 3, 4, 255];
    for i in 0..ACOUSTIC_RING_CAP {
        let effort_code = efforts[i % efforts.len()];
        let range_m = match effort_code {
            0 => 8.0,
            2 => 90.0,
            3 => 80.0,
            _ => 45.0,
        };
        let pkt = AcousticBroadcast {
            meme_id: (i as u32) + 1,
            town: 0,
            effort_code,
            barge_in: effort_code == 2 && (i % 4 == 2),
            range_m,
            ..AcousticBroadcast::default()
        };
        assert!(full.push_prioritized(pkt));
    }
    assert_eq!(full.len(), ACOUSTIC_RING_CAP);

    let mut sat_out = AcousticRing::new();
    for (dist, occ, amb) in [
        (1.0_f32, false, DEFAULT_AMBIENT_DB),
        (5.0, false, DEFAULT_AMBIENT_DB),
        (2.0, false, profile.ambient_db_spl),
        (15.0, true, DEFAULT_AMBIENT_DB),
        (200.0, false, 80.0),
    ] {
        let expected: Vec<AcousticBroadcast> = full
            .as_slice()
            .iter()
            .copied()
            .filter(|p| p.alerts_listener_at(dist, occ, amb))
            .collect();
        let n = full.filter_audible(dist, occ, amb, &mut sat_out);
        assert_eq!(n, expected.len());
        assert_eq!(sat_out.as_slice(), expected.as_slice());
    }
}
