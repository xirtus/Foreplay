// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Comprehensive C-ABI v3 contract tests for `foreplay_eris::society::cartridge`.
//!
//! Covers all 5 v3 exports (`eris_cartridge_dual_culture_for_town`,
//! `eris_dual_culture_eval_5`, `eris_dual_culture_eval_traits`,
//! `eris_cartridge_town_ambient_db`, `eris_cartridge_barge_in_count`):
//! null pointers, invalid towns, non-finite inputs, empty buckets, exact bit
//! parity with Rust APIs, compact 5-float vs full 8-float channel buffers,
//! overlapping pointers, unaligned `Aligned64` reads/writes with `0xA5` guard
//! bytes, crash-driven barge-in/ambient spikes, and reality-check debunking.

use foreplay_eris::acoustic::DEFAULT_AMBIENT_DB;
use foreplay_eris::society::cartridge::{
    DUAL_PROFILE_LANES, ERIS_ERR_INVALID_TOWN, ERIS_ERR_INVALID_VALUE, ERIS_ERR_NULL, ERIS_OK,
    ErisCityCartridge, ErisForecastResult, MAX_FORECAST_QUARTERS,
    eris_cartridge_active_meme_count, eris_cartridge_active_meme_id,
    eris_cartridge_apply_reality_check, eris_cartridge_barge_in_count, eris_cartridge_checksum_v2,
    eris_cartridge_create_v2, eris_cartridge_dual_culture_for_town, eris_cartridge_free,
    eris_cartridge_report_crash_v2, eris_cartridge_report_supply_shortage,
    eris_cartridge_step_hour_v2, eris_cartridge_step_seconds, eris_cartridge_town_ambient_db,
    eris_dual_culture_eval_5, eris_dual_culture_eval_traits, eris_time_crystal_forecast,
};
use foreplay_eris::society::media::{MemeKind, OutletKind, PersonaTraits};
use foreplay_eris::society::{
    CounterfactualShock, DUAL_CULTURE_LANES, DualCultureField, EventSchedule, SimpleRoadGraph,
    TimeCrystalCity, TimeCrystalTimeline,
};

#[repr(align(4))]
struct Aligned64([u8; 64]);

#[test]
fn v3_null_invalid_town_and_nonfinite_validation() {
    let mut channels = [0_f32; DUAL_CULTURE_LANES];
    let mut ambient_db = 0_f32;
    let mut barge_count = 0_u32;

    // SAFETY: Null handle pointers are explicitly rejected with ERIS_ERR_NULL;
    // all non-null output pointers refer to valid stack locals.
    unsafe {
        assert_eq!(
            eris_cartridge_dual_culture_for_town(std::ptr::null(), 0, channels.as_mut_ptr()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_dual_culture_for_town(std::ptr::null(), 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(std::ptr::null(), 0, 100, 10.0, &mut ambient_db),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(std::ptr::null(), 0, 100, f32::NAN, &mut ambient_db),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_barge_in_count(std::ptr::null(), 0, &mut barge_count),
            ERIS_ERR_NULL
        );
    }

    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    // SAFETY: `ptr` is uniquely owned in this test and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(2, 5, 10_000, 10_000, 10_000, 100, &mut ptr),
            ERIS_OK
        );

        // Null output pointers with valid handle return ERIS_ERR_NULL.
        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 0, 100, 10.0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 0, 100, f32::NAN, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_barge_in_count(ptr, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );

        // Non-finite `distance_m` returns ERIS_ERR_INVALID_VALUE (even with OOB town).
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                eris_cartridge_town_ambient_db(ptr, 0, 200, bad, &mut ambient_db),
                ERIS_ERR_INVALID_VALUE
            );
            assert_eq!(
                eris_cartridge_town_ambient_db(ptr, 99, 200, bad, &mut ambient_db),
                ERIS_ERR_INVALID_VALUE
            );
        }

        // Invalid town IDs (`town >= towns`) return ERIS_ERR_INVALID_TOWN.
        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 5, channels.as_mut_ptr()),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 5, 200, 10.0, &mut ambient_db),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_barge_in_count(ptr, 5, &mut barge_count),
            ERIS_ERR_INVALID_TOWN
        );

        // Valid empty town bucket (`town == 4` with `edges == 2 < towns == 5`) returns ERIS_OK.
        channels = [9.0; DUAL_CULTURE_LANES];
        barge_count = 77;
        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 4, channels.as_mut_ptr()),
            ERIS_OK
        );
        assert_eq!(channels, [0.0; DUAL_CULTURE_LANES]);
        assert_eq!(eris_cartridge_barge_in_count(ptr, 4, &mut barge_count), ERIS_OK);
        assert_eq!(barge_count, 0);
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 4, 200, 10.0, &mut ambient_db),
            ERIS_OK
        );
        assert!(
            ambient_db.is_finite() && (DEFAULT_AMBIENT_DB..=82.0).contains(&ambient_db),
            "unexpected empty-town ambient_db: {ambient_db}"
        );

        eris_cartridge_free(ptr);
    }

    // `towns == 0` normalizes to 1 valid town (0 valid, 1 invalid).
    let mut one_town: *mut ErisCityCartridge = std::ptr::null_mut();
    // SAFETY: `one_town` is uniquely owned in this test and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(4, 0, 0, 0, 0, 0, &mut one_town),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_dual_culture_for_town(one_town, 0, channels.as_mut_ptr()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_dual_culture_for_town(one_town, 1, channels.as_mut_ptr()),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(eris_cartridge_barge_in_count(one_town, 0, &mut barge_count), ERIS_OK);
        assert_eq!(
            eris_cartridge_barge_in_count(one_town, 1, &mut barge_count),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(one_town, 0, 50, 5.0, &mut ambient_db),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(one_town, 1, 50, 5.0, &mut ambient_db),
            ERIS_ERR_INVALID_TOWN
        );
        eris_cartridge_free(one_town);
    }
}

#[test]
fn dual_culture_for_town_matches_rust_field_bit_for_bit() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut got = [0_f32; DUAL_CULTURE_LANES];

    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );
        // Populate town 1 across interrupts, ads, rumors, cultural, and a debunked negative meme.
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 1, 11, 4, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 1, 5, 30, std::ptr::null_mut()),
            ERIS_OK
        );
        assert!(
            (*ptr)
                .state
                .media
                .broadcast(1, MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Buy cola")
                .is_some()
        );
        assert!(
            (*ptr)
                .state
                .media
                .broadcast(
                    1,
                    MemeKind::Cultural,
                    OutletKind::Eristagram,
                    u32::MAX,
                    "Pier festival",
                )
                .is_some()
        );
        let rumor_id = (*ptr)
            .state
            .media
            .broadcast(1, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "Bridge rumor");
        assert!(rumor_id.is_some());
        if let Some(id) = rumor_id {
            assert_eq!(eris_cartridge_apply_reality_check(ptr, id, 1.0), ERIS_OK);
        }

        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 1, got.as_mut_ptr()),
            ERIS_OK
        );
        let expected = DualCultureField::from_town(&(*ptr).state.media, 1);

        for i in 0..DUAL_CULTURE_LANES {
            assert_eq!(
                got[i].to_bits(),
                expected.channels[i].to_bits(),
                "dual culture lane {i} mismatch"
            );
        }
        assert!(got[0] > 0.0, "pos_interrupt should be positive");
        assert!(got[1] > 0.0, "pos_ad should be positive");
        assert!(got[3] > 0.0, "pos_cultural should be positive");
        assert!(got[4] < 0.0, "neg_backlash should be negative after debunked rumor");
        assert!(got[5] > 0.0 && got[5] <= 1.0, "active_load out of bounds");
        assert!(got[6] > 0.0 && got[6] <= 1.0, "mean_freshness out of bounds");
        assert!(got[7] > 0.0 && got[7] <= 1.0, "interrupt_ratio out of bounds");

        eris_cartridge_free(ptr);
    }
}

#[test]
fn dual_culture_eval_5_handles_null_nonfinite_compact_overlap_and_unaligned() {
    let channels_8: [f32; DUAL_CULTURE_LANES] = [0.65, 0.20, 0.15, 0.35, -0.40, 0.5, 0.9, 0.25];
    let channels_5: [f32; DUAL_PROFILE_LANES] = [0.65, 0.20, 0.15, 0.35, -0.40];
    let profile: [f32; DUAL_PROFILE_LANES] = [0.85, 0.45, 0.30, 0.55, 0.70];
    let expected = DualCultureField {
        channels: channels_8,
    }
    .eval(&profile);

    // Null pointers return 0.0.
    // SAFETY: Null pointers are explicitly handled; non-null pointers reference valid arrays.
    unsafe {
        assert_eq!(
            eris_dual_culture_eval_5(std::ptr::null(), profile.as_ptr()),
            0.0
        );
        assert_eq!(
            eris_dual_culture_eval_5(channels_8.as_ptr(), std::ptr::null()),
            0.0
        );
        assert_eq!(
            eris_dual_culture_eval_5(std::ptr::null(), std::ptr::null()),
            0.0
        );
    }

    // Both full 8-float and compact 5-float channel buffers match bit-for-bit,
    // and trailing summary lanes 5..8 (even if NaN) are never read.
    let mut poisoned_tail = channels_8;
    poisoned_tail[5] = f32::NAN;
    poisoned_tail[6] = f32::INFINITY;
    poisoned_tail[7] = f32::NEG_INFINITY;
    // SAFETY: `channels_8`, `poisoned_tail` (8 lanes), `channels_5` (5 lanes), and `profile`
    // (5 lanes) all satisfy the 5-lane readable contract.
    unsafe {
        let from_8 = eris_dual_culture_eval_5(channels_8.as_ptr(), profile.as_ptr());
        let from_5 = eris_dual_culture_eval_5(channels_5.as_ptr(), profile.as_ptr());
        let from_tail = eris_dual_culture_eval_5(poisoned_tail.as_ptr(), profile.as_ptr());
        assert_eq!(from_8.to_bits(), expected.to_bits());
        assert_eq!(from_5.to_bits(), expected.to_bits());
        assert_eq!(from_tail.to_bits(), expected.to_bits());
    }

    // Non-finite values and negative profile weights sanitize identically to Rust `eval`.
    let nonfinite_ch: [f32; DUAL_PROFILE_LANES] = [f32::NAN, 0.4, f32::INFINITY, -0.2, -0.5];
    let nonfinite_pr: [f32; DUAL_PROFILE_LANES] = [1.0, f32::NEG_INFINITY, 0.5, -2.0, 0.8];
    let expected_nf = DualCultureField {
        channels: [
            nonfinite_ch[0],
            nonfinite_ch[1],
            nonfinite_ch[2],
            nonfinite_ch[3],
            nonfinite_ch[4],
            0.0,
            0.0,
            0.0,
        ],
    }
    .eval(&nonfinite_pr);
    // SAFETY: Both arrays contain 5 readable `f32` lanes.
    unsafe {
        let got_nf = eris_dual_culture_eval_5(nonfinite_ch.as_ptr(), nonfinite_pr.as_ptr());
        assert!(got_nf.is_finite());
        assert_eq!(got_nf.to_bits(), expected_nf.to_bits());
    }

    // Identical (`channels == profile`) and partially overlapping pointers match Rust `eval`.
    let expected_self = DualCultureField {
        channels: channels_8,
    }
    .eval(&channels_5);
    let overlap: [f32; 8] = [0.7, 0.3, 0.5, 0.2, -0.4, 0.6, 0.9, 0.1];
    let ov_c = [overlap[0], overlap[1], overlap[2], overlap[3], overlap[4], 0.0, 0.0, 0.0];
    let ov_p = [overlap[2], overlap[3], overlap[4], overlap[5], overlap[6]];
    let expected_overlap = DualCultureField { channels: ov_c }.eval(&ov_p);
    // SAFETY: `channels_5` has 5 lanes; `overlap` has 8 lanes so offsets 0 and 2 each expose
    // 5 readable `f32` lanes. Overlapping reads are explicitly allowed via `read_unaligned`.
    unsafe {
        let got_self = eris_dual_culture_eval_5(channels_5.as_ptr(), channels_5.as_ptr());
        assert_eq!(got_self.to_bits(), expected_self.to_bits());

        let got_overlap = eris_dual_culture_eval_5(overlap.as_ptr(), overlap.as_ptr().add(2));
        assert_eq!(got_overlap.to_bits(), expected_overlap.to_bits());
    }

    // Genuinely 1-byte and 3-byte misaligned `Aligned64` buffers with `0xA5` guard bytes.
    let mut ch_buf = Aligned64([0xA5_u8; 64]);
    let mut pr_buf = Aligned64([0xA5_u8; 64]);
    let five_bytes = std::mem::size_of::<[f32; DUAL_PROFILE_LANES]>();
    // SAFETY: `ch_buf.0` and `pr_buf.0` are 64-byte stack arrays with 4-byte aligned bases;
    // offsets 1 and 3 leave 63 and 61 bytes (>= 20 bytes) strictly in bounds and disjoint.
    unsafe {
        let ch_ptr = ch_buf.0.as_mut_ptr().add(1);
        let pr_ptr = pr_buf.0.as_mut_ptr().add(3);
        assert_eq!((ch_ptr as usize) % std::mem::align_of::<f32>(), 1);
        assert_eq!((pr_ptr as usize) % std::mem::align_of::<f32>(), 3);

        std::ptr::copy_nonoverlapping(channels_5.as_ptr().cast::<u8>(), ch_ptr, five_bytes);
        std::ptr::copy_nonoverlapping(profile.as_ptr().cast::<u8>(), pr_ptr, five_bytes);

        let got_unaligned = eris_dual_culture_eval_5(ch_ptr.cast::<f32>(), pr_ptr.cast::<f32>());
        assert_eq!(got_unaligned.to_bits(), expected.to_bits());

        // Simultaneously misaligned AND identical overlapping pointer.
        let got_unaligned_self =
            eris_dual_culture_eval_5(ch_ptr.cast::<f32>(), ch_ptr.cast::<f32>());
        assert_eq!(got_unaligned_self.to_bits(), expected_self.to_bits());
    }

    assert_eq!(ch_buf.0[0], 0xA5);
    assert!(ch_buf.0[1 + five_bytes..].iter().all(|&b| b == 0xA5));
    assert!(pr_buf.0[..3].iter().all(|&b| b == 0xA5));
    assert!(pr_buf.0[3 + five_bytes..].iter().all(|&b| b == 0xA5));
}

#[test]
fn dual_culture_eval_traits_matches_rust_and_handles_null_compact_and_unaligned() {
    // SAFETY: Null pointer returns 0.0.
    unsafe {
        assert_eq!(eris_dual_culture_eval_traits(std::ptr::null(), 128, 128, 128, 128), 0.0);
    }

    let field = DualCultureField {
        channels: [0.55, 0.30, 0.25, 0.40, -0.35, 0.5, 0.8, 0.4],
    };
    let compact_5: [f32; DUAL_PROFILE_LANES] = [
        field.channels[0],
        field.channels[1],
        field.channels[2],
        field.channels[3],
        field.channels[4],
    ];

    // Check all 16 trait corners `(0 | 255)^4` plus deterministic resident samples.
    let mut samples = Vec::with_capacity(48);
    for idx in 0..16_u8 {
        samples.push(PersonaTraits {
            skepticism: if idx & 1 != 0 { 255 } else { 0 },
            social: if idx & 2 != 0 { 255 } else { 0 },
            status: if idx & 4 != 0 { 255 } else { 0 },
            impulsive: if idx & 8 != 0 { 255 } else { 0 },
            town: 0,
            salt: 0,
        });
    }
    for id in 0..32_u32 {
        samples.push(PersonaTraits::from_resident(id, 2));
    }

    let mut raw = Aligned64([0xA5_u8; 64]);
    let five_bytes = std::mem::size_of::<[f32; DUAL_PROFILE_LANES]>();
    // SAFETY: `raw.0` is a 64-byte stack array with 4-byte alignment; offset 3 leaves
    // 61 bytes (>= 20 bytes) strictly within bounds.
    unsafe {
        let unaligned_ptr = raw.0.as_mut_ptr().add(3);
        assert_eq!((unaligned_ptr as usize) % std::mem::align_of::<f32>(), 3);
        std::ptr::copy_nonoverlapping(compact_5.as_ptr().cast::<u8>(), unaligned_ptr, five_bytes);

        for traits in &samples {
            let expected = field.eval_traits(*traits);
            let profile = DualCultureField::npc_profile(*traits);
            let via_8 = eris_dual_culture_eval_traits(
                field.channels.as_ptr(),
                traits.skepticism,
                traits.social,
                traits.status,
                traits.impulsive,
            );
            let via_5 = eris_dual_culture_eval_traits(
                compact_5.as_ptr(),
                traits.skepticism,
                traits.social,
                traits.status,
                traits.impulsive,
            );
            let via_unaligned = eris_dual_culture_eval_traits(
                unaligned_ptr.cast::<f32>(),
                traits.skepticism,
                traits.social,
                traits.status,
                traits.impulsive,
            );
            let via_eval_5 = eris_dual_culture_eval_5(field.channels.as_ptr(), profile.as_ptr());

            assert_eq!(via_8.to_bits(), expected.to_bits());
            assert_eq!(via_5.to_bits(), expected.to_bits());
            assert_eq!(via_unaligned.to_bits(), expected.to_bits());
            assert_eq!(via_eval_5.to_bits(), expected.to_bits());
        }
    }

    assert!(raw.0[..3].iter().all(|&b| b == 0xA5));
    assert!(raw.0[3 + five_bytes..].iter().all(|&b| b == 0xA5));
}

#[test]
fn v3_unaligned_writes_preserve_a5_guard_bytes() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut aligned_dual = [0_f32; DUAL_CULTURE_LANES];
    let mut aligned_db = 0_f32;
    let mut aligned_barge = 0_u32;

    let mut dual_raw = Aligned64([0xA5_u8; 64]);
    let mut db_raw = Aligned64([0xA5_u8; 64]);
    let mut barge_raw = Aligned64([0xA5_u8; 64]);
    let dual_bytes = std::mem::size_of::<[f32; DUAL_CULTURE_LANES]>();

    // SAFETY: `ptr` is uniquely owned and freed before returning; all three `Aligned64`
    // buffers are 64-byte stack arrays with 4-byte aligned bases so offsets 1 and 3 leave
    // plenty of writable space strictly in bounds and disjoint from `ptr`.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 1, 7, 4, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 1, 1, 40, std::ptr::null_mut()),
            ERIS_OK
        );

        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 1, aligned_dual.as_mut_ptr()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 1, 500, 10.0, &mut aligned_db),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_barge_in_count(ptr, 1, &mut aligned_barge), ERIS_OK);
        assert_eq!(aligned_barge, 2);

        let dual_dst = dual_raw.0.as_mut_ptr().add(1);
        let db_dst = db_raw.0.as_mut_ptr().add(1);
        let barge_dst = barge_raw.0.as_mut_ptr().add(3);
        assert_eq!((dual_dst as usize) % std::mem::align_of::<f32>(), 1);
        assert_eq!((db_dst as usize) % std::mem::align_of::<f32>(), 1);
        assert_eq!((barge_dst as usize) % std::mem::align_of::<u32>(), 3);

        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 1, dual_dst.cast::<f32>()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 1, 500, 10.0, db_dst.cast::<f32>()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_barge_in_count(ptr, 1, barge_dst.cast::<u32>()),
            ERIS_OK
        );

        let got_dual: [f32; DUAL_CULTURE_LANES] = std::ptr::read_unaligned(dual_dst.cast());
        let got_db: f32 = std::ptr::read_unaligned(db_dst.cast());
        let got_barge: u32 = std::ptr::read_unaligned(barge_dst.cast());

        for i in 0..DUAL_CULTURE_LANES {
            assert_eq!(got_dual[i].to_bits(), aligned_dual[i].to_bits());
        }
        assert_eq!(got_db.to_bits(), aligned_db.to_bits());
        assert_eq!(got_barge, aligned_barge);

        eris_cartridge_free(ptr);
    }

    assert_eq!(dual_raw.0[0], 0xA5, "dual leading guard byte clobbered");
    assert!(
        dual_raw.0[1 + dual_bytes..].iter().all(|&b| b == 0xA5),
        "dual trailing guard bytes clobbered"
    );
    assert_eq!(db_raw.0[0], 0xA5, "ambient_db leading guard byte clobbered");
    assert!(
        db_raw.0[1 + std::mem::size_of::<f32>()..]
            .iter()
            .all(|&b| b == 0xA5),
        "ambient_db trailing guard bytes clobbered"
    );
    assert!(
        barge_raw.0[..3].iter().all(|&b| b == 0xA5),
        "barge_in leading guard bytes clobbered"
    );
    assert!(
        barge_raw.0[3 + std::mem::size_of::<u32>()..]
            .iter()
            .all(|&b| b == 0xA5),
        "barge_in trailing guard bytes clobbered"
    );
}

#[test]
fn crash_raises_barge_in_and_ambient_db_and_reality_check_debunks_barge_in() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let ring = SimpleRoadGraph::ring(16, 4);
    let mut barge_before = 99_u32;
    let mut barge_after = 0_u32;
    let mut barge_debunked = 99_u32;
    let mut db_before = 0_f32;
    let mut db_after = 0_f32;
    let mut inc_id = 0_u32;
    let mut meme_id = 0_u32;
    let mut active_count = 0_u32;
    let mut dual_live = [0_f32; DUAL_CULTURE_LANES];
    let mut dual_debunked = [0_f32; DUAL_CULTURE_LANES];

    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );

        // Baseline calm town 1 (edge 1 belongs to town `1 % 4 == 1`).
        assert_eq!(eris_cartridge_barge_in_count(ptr, 1, &mut barge_before), ERIS_OK);
        assert_eq!(barge_before, 0);
        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 1, 500, 8.0, &mut db_before),
            ERIS_OK
        );
        let expected_before = (*ptr)
            .state
            .town_acoustic_profile(&ring, 1, 500, 8.0)
            .ambient_db_spl;
        assert_eq!(db_before.to_bits(), expected_before.to_bits());
        assert!(db_before.is_finite() && (DEFAULT_AMBIENT_DB..=82.0).contains(&db_before));

        // Non-interrupt rumors in town 2 must NOT increment barge_in_count.
        assert!(
            (*ptr)
                .state
                .media
                .broadcast(2, MemeKind::Rumor, OutletKind::Eristagram, u32::MAX, "Calm rumor")
                .is_some()
        );
        let mut town2_barge = 99_u32;
        assert_eq!(eris_cartridge_barge_in_count(ptr, 2, &mut town2_barge), ERIS_OK);
        assert_eq!(town2_barge, 0);

        // Physical crash on edge 1 raises town 1 barge_in_count to 1 and spikes ambient dB SPL.
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 1, 42, 5, &mut inc_id),
            ERIS_OK
        );
        assert!(inc_id > 0);
        assert_eq!(eris_cartridge_barge_in_count(ptr, 1, &mut barge_after), ERIS_OK);
        assert_eq!(barge_after, 1);

        assert_eq!(
            eris_cartridge_town_ambient_db(ptr, 1, 500, 8.0, &mut db_after),
            ERIS_OK
        );
        let expected_after = (*ptr)
            .state
            .town_acoustic_profile(&ring, 1, 500, 8.0)
            .ambient_db_spl;
        assert_eq!(db_after.to_bits(), expected_after.to_bits());
        assert!(
            db_after > db_before,
            "crash should raise town ambient dB SPL ({db_before} -> {db_after})"
        );

        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 1, dual_live.as_mut_ptr()),
            ERIS_OK
        );
        assert!(dual_live[0] > 0.0, "live crash alert must populate pos_interrupt");
        let eval_live = eris_dual_culture_eval_traits(dual_live.as_ptr(), 40, 180, 140, 200);
        assert!(eval_live > 0.0, "live crash alert should yield positive trait affinity");

        // Reality check contradiction=1.0 drives sentiment negative, debunking barge_in back to 0.
        assert_eq!(eris_cartridge_active_meme_id(ptr, 1, 0, &mut meme_id), ERIS_OK);
        assert_eq!(eris_cartridge_apply_reality_check(ptr, meme_id, 1.0), ERIS_OK);

        assert_eq!(
            eris_cartridge_barge_in_count(ptr, 1, &mut barge_debunked),
            ERIS_OK
        );
        assert_eq!(barge_debunked, 0);

        // The meme itself stays active (with negative backlash), only barge_in drops to 0.
        assert_eq!(
            eris_cartridge_active_meme_count(ptr, 1, &mut active_count),
            ERIS_OK
        );
        assert_eq!(active_count, 1);

        assert_eq!(
            eris_cartridge_dual_culture_for_town(ptr, 1, dual_debunked.as_mut_ptr()),
            ERIS_OK
        );
        assert_eq!(dual_debunked[0], 0.0, "debunked alert should leave pos_interrupt at 0");
        assert!(dual_debunked[4] < 0.0, "debunked alert should populate neg_backlash");
        let eval_debunked =
            eris_dual_culture_eval_traits(dual_debunked.as_ptr(), 40, 180, 140, 200);
        assert!(
            eval_debunked < 0.0 && eval_debunked < eval_live,
            "debunked alert must flip dual culture affinity negative ({eval_live} -> {eval_debunked})"
        );

        eris_cartridge_free(ptr);
    }
}

#[test]
fn v3_1_step_seconds_validation_and_hour_parity() {
    let mut ptr_h: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut ptr_s: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut ptr_q: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut sum_h = 0_u64;
    let mut sum_s = 0_u64;
    let mut sum_q = 0_u64;
    let mut sum_zero = 0_u64;

    // SAFETY: Null handle is rejected cleanly; all non-null handles are uniquely owned and freed.
    unsafe {
        assert_eq!(eris_cartridge_step_seconds(std::ptr::null_mut(), 60.0), ERIS_ERR_NULL);
        assert_eq!(
            eris_cartridge_step_seconds(std::ptr::null_mut(), f32::NAN),
            ERIS_ERR_NULL
        );

        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr_h),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr_s),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr_q),
            ERIS_OK
        );

        // Reject negative, non-finite, and oversized durations.
        for bad in [-0.001_f32, -3600.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, 86_400.0 * 32.0] {
            assert_eq!(
                eris_cartridge_step_seconds(ptr_h, bad),
                ERIS_ERR_INVALID_VALUE,
                "expected ERIS_ERR_INVALID_VALUE for dt_seconds={bad}"
            );
        }

        // Seed identical incidents on all three cartridges.
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr_h, 2, 10, 4, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr_s, 2, 10, 4, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr_q, 2, 10, 4, std::ptr::null_mut()),
            ERIS_OK
        );

        // `0.0` and `-0.0` are exact no-ops.
        assert_eq!(eris_cartridge_checksum_v2(ptr_h, &mut sum_h), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(ptr_h, 0.0), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(ptr_h, -0.0), ERIS_OK);
        assert_eq!(eris_cartridge_checksum_v2(ptr_h, &mut sum_zero), ERIS_OK);
        assert_eq!(sum_zero, sum_h);

        // Compare `step_hour_v2()`, `2 × 1800.0`, and `4 × 900.0`.
        assert_eq!(eris_cartridge_step_hour_v2(ptr_h), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(ptr_s, 1_800.0), ERIS_OK);
        assert_eq!(eris_cartridge_step_seconds(ptr_s, 1_800.0), ERIS_OK);
        for _ in 0..4 {
            assert_eq!(eris_cartridge_step_seconds(ptr_q, 900.0), ERIS_OK);
        }

        assert_eq!(eris_cartridge_checksum_v2(ptr_h, &mut sum_h), ERIS_OK);
        assert_eq!(eris_cartridge_checksum_v2(ptr_s, &mut sum_s), ERIS_OK);
        assert_eq!(eris_cartridge_checksum_v2(ptr_q, &mut sum_q), ERIS_OK);
        assert_eq!(sum_s, sum_h, "2 × 1800.0s must match step_hour_v2()");
        assert_eq!(sum_q, sum_h, "4 × 900.0s must match step_hour_v2()");
        assert_eq!((*ptr_s).state.hour, (*ptr_h).state.hour);
        assert_eq!((*ptr_s).state.day, (*ptr_h).state.day);

        // Sub-second steps accumulate cleanly until crossing a full second.
        let before_sub = (*ptr_s).state.traffic.decay_remainder_s;
        assert_eq!(eris_cartridge_step_seconds(ptr_s, 0.5), ERIS_OK);
        assert_eq!((*ptr_s).state.traffic.decay_remainder_s, before_sub);
        assert_eq!(eris_cartridge_step_seconds(ptr_s, 0.5), ERIS_OK);
        assert_eq!((*ptr_s).state.traffic.decay_remainder_s, before_sub + 1);

        // Multi-hour single call (`5400.0s` = 1.5 hours) rolls hour by 1 and accumulates 1800s.
        let hour_before = (*ptr_h).state.hour;
        assert_eq!(eris_cartridge_step_seconds(ptr_h, 5_400.0), ERIS_OK);
        assert_eq!((*ptr_h).state.hour, (hour_before + 1) % 24);

        eris_cartridge_free(ptr_h);
        eris_cartridge_free(ptr_s);
        eris_cartridge_free(ptr_q);
    }
}

#[test]
fn v3_1_time_crystal_forecast_validation_parity_and_unaligned_write() {
    let mut out = ErisForecastResult::default();

    // SAFETY: Null pointer and invalid quarter bounds are rejected before writing.
    unsafe {
        assert_eq!(
            eris_time_crystal_forecast(8, 250, 30, 0, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_time_crystal_forecast(0, 250, 30, 0, 0, &mut out),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_time_crystal_forecast(MAX_FORECAST_QUARTERS + 1, 250, 30, 0, 0, &mut out),
            ERIS_ERR_INVALID_VALUE
        );
    }

    let quarters = 16_u32;
    let pop_per_quarter = 500_u32;
    let days = 30_u32;
    let stimulus = 25_000_i64;
    let ration_loss = 1_200_u32;

    let city = TimeCrystalCity::metropolis(quarters as usize, pop_per_quarter);
    let timeline = TimeCrystalTimeline::new(city);
    let schedule = EventSchedule::default();
    let shocks = [
        CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: stimulus,
        },
        CounterfactualShock::CitywideRationShock {
            units_lost: ration_loss,
        },
    ];
    let (baseline_end, _fork_end, diff) =
        timeline.simulate_counterfactual(days, &schedule, &shocks);
    let expected_pop = baseline_end.total_population();
    let expected_checksum = TimeCrystalTimeline::new(baseline_end).checksum();

    #[repr(align(8))]
    struct Aligned96([u8; 96]);

    let mut second = ErisForecastResult::default();
    let mut raw_wide = Aligned96([0xA5_u8; 96]);
    let result_size = std::mem::size_of::<ErisForecastResult>();
    assert_eq!(result_size, 72);

    // SAFETY: `out`, `second`, and `raw_wide.0[3..3+72]` are writable for 72 bytes.
    unsafe {
        assert_eq!(
            eris_time_crystal_forecast(quarters, pop_per_quarter, days, stimulus, ration_loss, &mut out),
            ERIS_OK
        );
        assert_eq!(
            eris_time_crystal_forecast(quarters, pop_per_quarter, days, stimulus, ration_loss, &mut second),
            ERIS_OK
        );
        let unaligned_dst = raw_wide.0.as_mut_ptr().add(3);
        assert_eq!((unaligned_dst as usize) % std::mem::align_of::<ErisForecastResult>(), 3);
        assert_eq!(
            eris_time_crystal_forecast(
                quarters,
                pop_per_quarter,
                days,
                stimulus,
                ration_loss,
                unaligned_dst.cast::<ErisForecastResult>(),
            ),
            ERIS_OK
        );
        let from_unaligned: ErisForecastResult = std::ptr::read_unaligned(unaligned_dst.cast());
        assert_eq!(from_unaligned, out);
    }

    assert!(raw_wide.0[..3].iter().all(|&b| b == 0xA5));
    assert!(raw_wide.0[3 + result_size..].iter().all(|&b| b == 0xA5));

    assert_eq!(out, second, "forecast must be deterministic");
    assert_eq!(out.final_population, expected_pop);
    assert_eq!(out.baseline_cash_drift_cents, 0);
    assert_eq!(out.fork_cash_drift_cents, 0);
    assert_eq!(out.delta_households_cents, diff.delta_households_cents as i64);
    assert_eq!(out.delta_merchants_cents, diff.delta_merchants_cents as i64);
    assert_eq!(out.delta_food_stock, diff.delta_food_stock as i64);
    assert_eq!(out.delta_shortages, diff.delta_shortages);
    assert_eq!(out.timeline_checksum, expected_checksum);
    assert_eq!(out.final_day, days);
    assert_eq!(out.quarters, quarters);
    assert_eq!(
        out.delta_households_cents + out.delta_merchants_cents,
        0,
        "stimulus must remain strictly zero-sum across households and merchants"
    );
    assert!(out.delta_food_stock < 0, "ration shock must reduce food stock");
}
