// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Regression and physical-contagion integration tests covering:
//! 1. `NaN`-salience & `NaN`-prune guards in [`RumorSlot`] / [`VenueRumorRing`].
//! 2. [`CityRumorBoard::on_patron_enter`] decayed eviction after multi-day aging.
//! 3. Zero-alloc Acoustic <-> Rumor spatial contagion, inverse-square crowd/wall masking,
//!    [`venue_noise_boost_db`] bounds, and [`AcousticRing`] 64-bit Bloom dedup wraparound.

#![forbid(unsafe_code)]

use foreplay_eris::acoustic::{
    ALERT_AUDIBILITY_THRESHOLD, CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, SHOUT_DB_SPL,
    WHISPER_DB_SPL,
};
use foreplay_eris::living::life::DAY;
use foreplay_eris::living::rumor::{
    CityRumorBoard, DEFAULT_HALF_LIFE_S, PatronRumorState, RING_SLOTS, RumorSlot,
    TOPIC_FLAG_DANGER, TOPIC_FLAG_FLIRT, TOPIC_FLAG_MAJOR, VenueRumorRing,
};
use foreplay_eris::living::story::What;
use foreplay_eris::society::acoustic_gossip::{
    AcousticBroadcast, AcousticRing, CrowdAcousticProfile, acoustic_from_rumor_slot,
    emit_venue_acoustics, propagate_acoustic_to_patrons, venue_noise_boost_db,
};

#[test]
fn struct_size_invariants_preserved() {
    assert_eq!(std::mem::size_of::<RumorSlot>(), 16);
    assert_eq!(std::mem::size_of::<VenueRumorRing>(), 144);
    assert_eq!(std::mem::size_of::<AcousticBroadcast>(), 120);
    assert_eq!(std::mem::size_of::<CrowdAcousticProfile>(), 32);
}

#[test]
fn nan_timestamp_or_clock_never_returns_max_salience_or_wipes_ring() {
    let inv_hl = 1.0 / DEFAULT_HALF_LIFE_S;
    let poisoned = RumorSlot {
        event_id: 9_001,
        salience_u16: u16::MAX,
        topic_hash_u16: TOPIC_FLAG_DANGER | TOPIC_FLAG_MAJOR,
        timestamp_s: f32::NAN,
        origin_who: 7,
    };

    // Bug 1 regression: NaN timestamp previously saturated `(age * scale) as u32` to 0
    // shift and returned full salience (~1.0) instead of 0.0.
    let eff_nan_ts = poisoned.effective_salience(100.0, inv_hl);
    assert_eq!(eff_nan_ts.to_bits(), 0.0_f32.to_bits());

    for bad_ts in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let slot = RumorSlot {
            timestamp_s: bad_ts,
            ..poisoned
        };
        assert_eq!(slot.effective_salience(100.0, inv_hl), 0.0);
    }

    let valid = RumorSlot::from_event(42, What::Died, 100.0, 1);
    assert!(valid.effective_salience(100.0, inv_hl) > 0.99);
    for bad_now in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(valid.effective_salience(bad_now, inv_hl), 0.0);
    }
    for bad_inv_hl in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        assert_eq!(valid.effective_salience(200.0, bad_inv_hl), 0.0);
    }

    // Overflowing `now_s - timestamp_s` must also return 0.0 rather than max salience.
    let extreme = RumorSlot {
        timestamp_s: -f32::MAX,
        ..poisoned
    };
    assert_eq!(extreme.effective_salience(f32::MAX, inv_hl), 0.0);

    // Non-finite `now_s` or `cutoff_s` in `decay_and_prune` must never wipe a valid ring
    // or poison `last_prune_s`.
    let mut ring = VenueRumorRing::new();
    assert!(ring.post(RumorSlot::from_event(10, What::Mugged, 50.0, 1)));
    assert!(ring.post(RumorSlot::from_event(11, What::Flirted, 60.0, 2)));
    ring.last_prune_s = 75.0;
    let bloom_before = ring.bloom;

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(ring.decay_and_prune(bad, 1_000.0), 0);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.bloom, bloom_before);
        assert_eq!(ring.last_prune_s, 75.0);

        assert_eq!(ring.decay_and_prune(100.0, bad), 0);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.bloom, bloom_before);
        assert_eq!(ring.last_prune_s, 75.0);
    }

    // A poisoned NaN-timestamp slot inside a ring is cleanly evicted by finite pruning
    // while valid slots survive.
    assert!(ring.post(poisoned));
    assert_eq!(ring.len(), 3);
    let pruned = ring.decay_and_prune(100.0, 1_000.0);
    assert_eq!(pruned, 1);
    assert_eq!(ring.len(), 2);
    assert!(!ring.contains_event(poisoned.event_id));
    assert!(ring.contains_event(10));
    assert!(ring.contains_event(11));
}

#[test]
fn on_patron_enter_evicts_decayed_day0_zombies_after_20_days_preserving_day0() {
    let mut board = CityRumorBoard::new(1);

    // Fill venue 0 on Day 0 with 8 maximum-salience What::Died events.
    for i in 1u32..=(RING_SLOTS as u32) {
        let zombie = RumorSlot::from_event(i, What::Died, 10.0 + i as f32, i);
        assert!(board.on_patron_enter(0, Some(zombie), zombie.bloom_bits(), 10.0 + i as f32));
    }
    let ring = board.ring(0).expect("venue 0 exists");
    assert_eq!(ring.len(), RING_SLOTS);

    // On Day 0 (fresh), low-salience gossip must still be rejected so high-salience
    // events retain Day-0 protection.
    let day0_gossip = RumorSlot::from_event(500, What::Spilled, 30.0, 99);
    assert!(!board.on_patron_enter(0, Some(day0_gossip), day0_gossip.bloom_bits(), 30.0));
    assert!(!board.ring(0).expect("venue 0 exists").contains_event(500));

    // Bug 2 regression: after 20 days (> 6 half-lives), fresh crimes AND flirts arriving
    // via on_patron_enter must evict stale Day-0 zombies instead of locking permanently.
    let day20_s = 20.0 * DAY as f32;
    let fresh_crime = RumorSlot::from_event(1_001, What::Mugged, day20_s, 77);
    assert!(
        board.on_patron_enter(0, Some(fresh_crime), fresh_crime.bloom_bits(), day20_s),
        "fresh Day-20 crime must evict decayed Day-0 zombie"
    );
    let fresh_flirt = RumorSlot::from_event(1_002, What::Flirted, day20_s + 5.0, 88);
    assert!(
        board.on_patron_enter(0, Some(fresh_flirt), fresh_flirt.bloom_bits(), day20_s + 5.0),
        "fresh Day-20 flirt must evict another decayed Day-0 zombie"
    );

    let ring = board.ring(0).expect("venue 0 exists");
    assert_eq!(ring.len(), RING_SLOTS);
    assert!(ring.contains_event(1_001));
    assert!(ring.contains_event(1_002));
    assert!(
        !ring.contains_event(1),
        "oldest decayed Day-0 zombie should have been evicted first"
    );
}

#[test]
fn acoustic_from_rumor_slot_mapping_and_emit_venue_acoustics_priority() {
    let danger = RumorSlot::from_event(201, What::Threatened, 100.0, 10);
    let major = RumorSlot::from_event(202, What::Died, 100.0, 11);
    let flirt = RumorSlot::from_event(203, What::Flirted, 100.0, 12);
    let gossip = RumorSlot::from_event(204, What::Drunk, 100.0, 13);

    let pkt_danger = acoustic_from_rumor_slot(danger, 3, "Knife fight outside!");
    assert_eq!(
        pkt_danger,
        AcousticBroadcast::from_rumor_slot(danger, 3, "Knife fight outside!")
    );
    assert_ne!(pkt_danger.meme_id, 0);
    assert_eq!(pkt_danger.town, 3);
    assert_eq!(pkt_danger.effort_code, 2);
    assert_eq!(pkt_danger.db_spl_1m(), SHOUT_DB_SPL);
    assert!(pkt_danger.barge_in);
    assert_eq!(pkt_danger.range_m, 90.0);
    assert!(pkt_danger.viseme_hints.iter().all(|&v| v <= 14));

    let pkt_major = acoustic_from_rumor_slot(major, 3, "Mayor collapsed");
    assert_ne!(pkt_major.meme_id, 0);
    assert_ne!(pkt_major.meme_id, pkt_danger.meme_id);
    assert_eq!(pkt_major.effort_code, 2);
    assert_eq!(pkt_major.db_spl_1m(), SHOUT_DB_SPL);
    assert!(pkt_major.barge_in);

    let pkt_flirt = acoustic_from_rumor_slot(flirt, 3, "Meet me by the pier");
    assert_ne!(pkt_flirt.meme_id, 0);
    assert_eq!(pkt_flirt.effort_code, 0);
    assert_eq!(pkt_flirt.db_spl_1m(), WHISPER_DB_SPL);
    assert!(!pkt_flirt.barge_in);
    assert_eq!(pkt_flirt.range_m, 8.0);

    let pkt_gossip = acoustic_from_rumor_slot(gossip, 3, "Tavern ran out of ale");
    assert_ne!(pkt_gossip.meme_id, 0);
    assert_eq!(pkt_gossip.effort_code, 1);
    assert_eq!(pkt_gossip.db_spl_1m(), CONVERSATION_DB_SPL);
    assert!(!pkt_gossip.barge_in);
    assert_eq!(pkt_gossip.range_m, 45.0);

    // Non-finite timestamp still produces a deterministic non-zero meme_id and finite floats.
    let nan_slot = RumorSlot {
        timestamp_s: f32::NAN,
        ..danger
    };
    let pkt_nan = acoustic_from_rumor_slot(nan_slot, 3, "é".repeat(60).as_str());
    assert_ne!(pkt_nan.meme_id, 0);
    assert!(pkt_nan.range_m.is_finite());
    assert!(pkt_nan.headline().len() <= 96);

    // emit_venue_acoustics orders barge_in first, then higher decayed salience first,
    // and skips decayed-out / NaN slots.
    let now_s = 10.0 * DAY as f32;
    let old_danger = RumorSlot::from_event(301, What::Mugged, 0.0, 1);
    let fresh_danger = RumorSlot::from_event(302, What::Mugged, now_s, 2);
    let fresh_flirt = RumorSlot::from_event(303, What::Flirted, now_s, 3);
    let ancient_dead = RumorSlot::from_event(304, What::Drunk, now_s - 60.0 * DAY as f32, 4);

    let mut venue = VenueRumorRing::new();
    assert!(venue.post(old_danger));
    assert!(venue.post(fresh_danger));
    assert!(venue.post(fresh_flirt));
    assert!(venue.post(ancient_dead));
    assert!(venue.post(nan_slot));

    let mut out = AcousticRing::new();
    let count = emit_venue_acoustics(&venue, 1, now_s, DEFAULT_HALF_LIFE_S, &mut out);
    assert_eq!(count, 3, "ancient decayed and NaN slots must be skipped");
    assert!(out.has_barge_in());
    let fresh_danger_id = acoustic_from_rumor_slot(fresh_danger, 1, "").meme_id;
    let old_danger_id = acoustic_from_rumor_slot(old_danger, 1, "").meme_id;
    let fresh_flirt_id = acoustic_from_rumor_slot(fresh_flirt, 1, "").meme_id;
    assert_eq!(
        out.as_slice().iter().map(|p| p.meme_id).collect::<Vec<_>>(),
        vec![fresh_danger_id, old_danger_id, fresh_flirt_id]
    );
}

#[test]
fn physical_acoustic_masking_quiet_vs_panicked_plaza_vs_wall_occlusion() {
    let now_s = 500.0_f32;
    let flirt_slot = RumorSlot::from_event(101, What::Flirted, now_s, 7);
    let danger_slot = RumorSlot::from_event(202, What::Mugged, now_s, 9);

    let mut source_venue = VenueRumorRing::new();
    assert!(source_venue.post(flirt_slot));
    assert!(source_venue.post(danger_slot));

    let mut acoustic_ring = AcousticRing::new();
    let emitted = emit_venue_acoustics(
        &source_venue,
        0,
        now_s,
        DEFAULT_HALF_LIFE_S,
        &mut acoustic_ring,
    );
    assert_eq!(emitted, 2);
    let shout_pkt = acoustic_ring.as_slice()[0];
    let whisper_pkt = acoustic_ring.as_slice()[1];
    assert_eq!(shout_pkt.effort_code, 2);
    assert!(shout_pkt.barge_in);
    assert_eq!(whisper_pkt.effort_code, 0);
    assert!(!whisper_pkt.barge_in);

    // 1. Quiet town (38 dB): within intimate whisper range (1.0 m < 1.26 m exact 0-dB range),
    //    BOTH 40 dB whisper (TOPIC_FLAG_FLIRT) and 88 dB shout (TOPIC_FLAG_DANGER) infect listeners.
    let quiet_listeners = [(1.0_f32, false), (1.1_f32, false)];
    let mut quiet_patrons = [PatronRumorState::default(); 2];
    let mut quiet_target = VenueRumorRing::new();
    let quiet_hits = propagate_acoustic_to_patrons(
        &acoustic_ring,
        &quiet_listeners,
        DEFAULT_AMBIENT_DB,
        now_s,
        DEFAULT_HALF_LIFE_S,
        &mut quiet_patrons,
        Some(&mut quiet_target),
    );
    assert_eq!(quiet_hits, 4, "both listeners must hear both whisper and shout");
    for patron in &quiet_patrons {
        assert!(!patron.recent_flirt.is_empty());
        assert_eq!(patron.recent_flirt.event_id, whisper_pkt.meme_id);
        assert_ne!(patron.recent_flirt.topic_hash_u16 & TOPIC_FLAG_FLIRT, 0);
        assert_ne!(patron.bloom & RumorSlot::bloom_bits_for(shout_pkt.meme_id), 0);
    }
    assert!(quiet_target.contains_event(shout_pkt.meme_id));
    assert!(quiet_target.contains_event(whisper_pkt.meme_id));

    // Repeat call immediately fast-skips all already-heard rumors via Patron Bloom filter.
    let repeat_hits = propagate_acoustic_to_patrons(
        &acoustic_ring,
        &quiet_listeners,
        DEFAULT_AMBIENT_DB,
        now_s,
        DEFAULT_HALF_LIFE_S,
        &mut quiet_patrons,
        Some(&mut quiet_target),
    );
    assert_eq!(repeat_hits, 0);

    // In a hushed indoor room (25 dB) at 1.5 m, whisper exceeds ALERT_AUDIBILITY_THRESHOLD
    // and both whisper + shout infect; at 38 dB and 1.5 m, inverse-square attenuation drops
    // the 40 dB whisper below ambient (36.48 dB < 38 dB) while the 88 dB shout still infects.
    let mut indoor_patrons = [PatronRumorState::default(); 1];
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(1.5_f32, false)],
            25.0,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut indoor_patrons,
            None,
        ),
        2
    );
    assert_eq!(indoor_patrons[0].recent_flirt.event_id, whisper_pkt.meme_id);

    let mut town_1_5m = [PatronRumorState::default(); 1];
    assert_eq!(whisper_pkt.audibility_at(1.5, false, DEFAULT_AMBIENT_DB), 0.0);
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(1.5_f32, false)],
            DEFAULT_AMBIENT_DB,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut town_1_5m,
            None,
        ),
        1
    );
    assert!(town_1_5m[0].recent_flirt.is_empty());
    assert_eq!(town_1_5m[0].top.event_id, shout_pkt.meme_id);

    // 2. Panicked plaza (72 dB) at 2.0 m: 40 dB whisper infects 0 listeners, while 88 dB
    //    danger shout (audibility ~0.375 >= 0.35) pierces the crowd and infects listeners
    //    and target_venue.
    assert_eq!(whisper_pkt.audibility_at(2.0, false, 72.0), 0.0);
    assert!(shout_pkt.audibility_at(2.0, false, 72.0) >= ALERT_AUDIBILITY_THRESHOLD);
    let plaza_listeners = [(2.0_f32, false); 3];
    let mut plaza_patrons = [PatronRumorState::default(); 3];
    let mut plaza_target = VenueRumorRing::new();
    let plaza_hits = propagate_acoustic_to_patrons(
        &acoustic_ring,
        &plaza_listeners,
        72.0,
        now_s,
        DEFAULT_HALF_LIFE_S,
        &mut plaza_patrons,
        Some(&mut plaza_target),
    );
    assert_eq!(plaza_hits, 3, "only the 88 dB shout should pierce the 72 dB plaza");
    for patron in &plaza_patrons {
        assert!(
            patron.recent_flirt.is_empty(),
            "40 dB whisper must infect 0 listeners in 72 dB plaza"
        );
        assert_eq!(patron.top.event_id, shout_pkt.meme_id);
        assert_ne!(patron.top.topic_hash_u16 & TOPIC_FLAG_DANGER, 0);
    }
    assert!(plaza_target.contains_event(shout_pkt.meme_id));
    assert!(!plaza_target.contains_event(whisper_pkt.meme_id));

    // 3. Behind wall occlusion at 15 m: shout is masked (< 0.35 in 38 dB, 0.0 in 72 dB)
    //    while open-air 15 m in 38 dB still pierces.
    assert!(!shout_pkt.alerts_listener_at(15.0, true, DEFAULT_AMBIENT_DB));
    assert!(shout_pkt.alerts_listener_at(15.0, false, DEFAULT_AMBIENT_DB));
    let mut occ_patrons = [PatronRumorState::default(); 2];
    let mut occ_target = VenueRumorRing::new();
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(15.0_f32, true), (15.0_f32, true)],
            DEFAULT_AMBIENT_DB,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut occ_patrons,
            Some(&mut occ_target),
        ),
        0
    );
    assert!(occ_target.is_empty());
    assert!(occ_patrons.iter().all(|p| p.top.is_empty() && p.bloom == 0));

    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(15.0_f32, true)],
            72.0,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut occ_patrons[..1],
            Some(&mut occ_target),
        ),
        0
    );
    assert!(occ_target.is_empty());

    // Open-air 15 m in 38 dB hears the shout.
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(15.0_f32, false)],
            DEFAULT_AMBIENT_DB,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut occ_patrons[..1],
            Some(&mut occ_target),
        ),
        1
    );
    assert!(occ_target.contains_event(shout_pkt.meme_id));

    // Non-finite inputs safely produce zero infections.
    let mut bad_patrons = [PatronRumorState::default(); 1];
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(f32::NAN, false)],
            DEFAULT_AMBIENT_DB,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut bad_patrons,
            None,
        ),
        0
    );
    assert_eq!(
        propagate_acoustic_to_patrons(
            &acoustic_ring,
            &[(1.0, false)],
            f32::NAN,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut bad_patrons,
            None,
        ),
        0
    );
}

#[test]
fn venue_noise_boost_db_finite_bounded_monotonic_and_never_negative_zero() {
    let mut ring = VenueRumorRing::new();
    let empty_boost = venue_noise_boost_db(&ring, 100.0, DEFAULT_HALF_LIFE_S);
    assert_eq!(empty_boost.to_bits(), 0.0_f32.to_bits());

    // Flirts and ordinary gossip add zero agitation boost.
    assert!(ring.post(RumorSlot::from_event(1, What::Flirted, 100.0, 1)));
    assert!(ring.post(RumorSlot::from_event(2, What::Drunk, 100.0, 2)));
    assert_eq!(
        venue_noise_boost_db(&ring, 100.0, DEFAULT_HALF_LIFE_S).to_bits(),
        0.0_f32.to_bits()
    );

    // Poisoned NaN-timestamp danger slot adds zero boost and never leaks NaN or -0.0.
    assert!(ring.post(RumorSlot {
        event_id: 3,
        salience_u16: u16::MAX,
        topic_hash_u16: TOPIC_FLAG_DANGER | TOPIC_FLAG_MAJOR,
        timestamp_s: f32::NAN,
        origin_who: 3,
    }));
    assert_eq!(
        venue_noise_boost_db(&ring, 100.0, DEFAULT_HALF_LIFE_S).to_bits(),
        0.0_f32.to_bits()
    );

    // Fresh danger/major rumors raise boost monotonically within (0.0, 18.0] and decay over time.
    ring.clear();
    assert!(ring.post(RumorSlot::from_event(10, What::Threatened, 100.0, 10)));
    let boost_one = venue_noise_boost_db(&ring, 100.0, DEFAULT_HALF_LIFE_S);
    assert!(boost_one.is_finite() && boost_one > 0.0 && boost_one <= 18.0);

    for i in 11u32..18 {
        assert!(ring.post(RumorSlot::new(
            i,
            1.0,
            TOPIC_FLAG_DANGER | TOPIC_FLAG_MAJOR,
            100.0,
            i,
        )));
    }
    let boost_full = venue_noise_boost_db(&ring, 100.0, DEFAULT_HALF_LIFE_S);
    assert!(boost_full.is_finite() && boost_full > boost_one && boost_full <= 18.0);

    let boost_later = venue_noise_boost_db(&ring, 100.0 + 3.0 * DAY as f32, DEFAULT_HALF_LIFE_S);
    assert!(boost_later.is_finite() && boost_later > 0.0 && boost_later < boost_full);

    let boost_ancient =
        venue_noise_boost_db(&ring, 100.0 + 60.0 * DAY as f32, DEFAULT_HALF_LIFE_S);
    assert_eq!(boost_ancient.to_bits(), 0.0_f32.to_bits());

    // Non-finite or non-positive parameters always return exact +0.0.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0] {
        let b1 = venue_noise_boost_db(&ring, bad, DEFAULT_HALF_LIFE_S);
        assert!(b1.is_finite() && (0.0..=18.0).contains(&b1));
        assert_ne!(b1.to_bits(), (-0.0_f32).to_bits());
    }
    for bad_hl in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, -10.0] {
        assert_eq!(
            venue_noise_boost_db(&ring, 100.0, bad_hl).to_bits(),
            0.0_f32.to_bits()
        );
    }
}

#[test]
fn acoustic_ring_bloom_dedup_wraparound_exactness_over_80_ids() {
    let mut ring = AcousticRing::new();
    assert_eq!(ring.seen_bloom(), 0);
    ring.mark_seen(0);
    assert_eq!(ring.seen_bloom(), 0);
    assert!(!ring.was_seen(0));

    // Push 96 distinct IDs (> 80, wrapping the 64-entry seen_ids window) and verify
    // zero false positives, zero false negatives, and zero stale Bloom bits at every wrap step.
    for id in 1u32..=96 {
        ring.mark_seen(id);
        // Repeating the same ID must be a no-op that never evicts live entries.
        ring.mark_seen(id);

        let window_start = id.saturating_sub(63).max(1);
        for evicted in 1..window_start {
            assert!(
                !ring.was_seen(evicted),
                "evicted ID {evicted} must not report seen after pushing {id}"
            );
        }
        for active in window_start..=id {
            assert!(
                ring.was_seen(active),
                "active window ID {active} must remain seen after pushing {id}"
            );
        }
        for probe in 10_000u32..10_064 {
            assert!(
                !ring.was_seen(probe),
                "unseen probe ID {probe} must never produce a false positive"
            );
        }

        // Exact Bloom mask check: seen_bloom must match the bitwise OR of the active 64-ID window
        // with zero stale bits lingering from evicted IDs.
        let mut expected_bloom = 0u64;
        for active in window_start..=id {
            expected_bloom |= RumorSlot::bloom_bits_for(active);
        }
        assert_eq!(
            ring.seen_bloom(),
            expected_bloom,
            "seen_bloom must stay exact with zero stale bits at id={id}"
        );
    }

    // clear() preserves seen_ids and seen_bloom; reset_dedup() wipes both cleanly.
    let bloom_before_clear = ring.seen_bloom();
    assert_ne!(bloom_before_clear, 0);
    ring.clear();
    assert_eq!(ring.seen_bloom(), bloom_before_clear);
    assert!(ring.was_seen(96));
    assert!(!ring.was_seen(1));

    ring.reset_dedup();
    assert_eq!(ring.seen_bloom(), 0);
    for id in 1u32..=96 {
        assert!(!ring.was_seen(id));
    }

    // Also verify wraparound exactness through drain_up_to().
    for id in 1_001u32..=1_084 {
        assert!(ring.push_prioritized(AcousticBroadcast {
            meme_id: id,
            effort_code: 1,
            range_m: 45.0,
            ..AcousticBroadcast::default()
        }));
        assert_eq!(ring.drain_up_to(1, |_| {}), 1);
    }
    for evicted in 1_001u32..=1_020 {
        assert!(!ring.was_seen(evicted));
    }
    for active in 1_021u32..=1_084 {
        assert!(ring.was_seen(active));
    }
}
