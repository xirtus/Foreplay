// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Comprehensive C-ABI v2 contract tests for `foreplay_eris::society::cartridge`.

use foreplay_eris::society::{CULTURE_AXES, CultureField};
use foreplay_eris::society::cartridge::{
    ERIS_ERR_BUFFER_TOO_SMALL, ERIS_ERR_INVALID_EDGES, ERIS_ERR_INVALID_TOWN,
    ERIS_ERR_INVALID_VALUE, ERIS_ERR_NOT_FOUND, ERIS_ERR_NULL, ERIS_ERR_OOB_EDGE, ERIS_ERR_PANIC,
    ERIS_OK, ErisCityCartridge, MAX_CARTRIDGE_EDGES, eris_cartridge_active_meme_count,
    eris_cartridge_active_meme_headline, eris_cartridge_active_meme_id,
    eris_cartridge_apply_reality_check,
    eris_cartridge_checksum, eris_cartridge_checksum_v2, eris_cartridge_create_v2,
    eris_cartridge_culture_field_for_town, eris_cartridge_delayed_units,
    eris_cartridge_edge_congestion, eris_cartridge_edge_count, eris_cartridge_free,
    eris_cartridge_ledger_delta_cents, eris_cartridge_new, eris_cartridge_report_crash,
    eris_cartridge_report_crash_v2, eris_cartridge_report_road_block,
    eris_cartridge_report_supply_shortage, eris_cartridge_step_hour, eris_cartridge_step_hour_v2,
    eris_culture_eval_8,
};
use foreplay_eris::society::media::{MemeKind, OutletKind};

#[test]
fn status_codes_match_frozen_contract() {
    assert_eq!(ERIS_OK, 0);
    assert_eq!(ERIS_ERR_NULL, -1);
    assert_eq!(ERIS_ERR_INVALID_EDGES, -2);
    assert_eq!(ERIS_ERR_OOB_EDGE, -3);
    assert_eq!(ERIS_ERR_INVALID_TOWN, -4);
    assert_eq!(ERIS_ERR_BUFFER_TOO_SMALL, -5);
    assert_eq!(ERIS_ERR_NOT_FOUND, -6);
    assert_eq!(ERIS_ERR_INVALID_VALUE, -7);
    assert_eq!(ERIS_ERR_PANIC, -8);
}

#[test]
fn create_v2_validates_edges_and_null_and_clears_out_ptr() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::dangling_mut();
    // SAFETY: Passing valid writable `out_ptr` with invalid `edges == 0`.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(0, 1, 0, 0, 0, 0, &mut ptr),
            ERIS_ERR_INVALID_EDGES
        );
    }
    assert!(ptr.is_null(), "failed create_v2 must write null to out_ptr");

    ptr = std::ptr::dangling_mut();
    // SAFETY: Passing valid writable `out_ptr` with `edges > MAX_CARTRIDGE_EDGES`.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(MAX_CARTRIDGE_EDGES + 1, 1, 0, 0, 0, 0, &mut ptr),
            ERIS_ERR_INVALID_EDGES
        );
    }
    assert!(ptr.is_null(), "oversized create_v2 must write null to out_ptr");

    // SAFETY: Null `out_ptr` and null `free` must both be safe no-ops.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(8, 2, 0, 0, 0, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        eris_cartridge_free(std::ptr::null_mut());
    }
}

#[test]
fn null_pointers_return_err_null_across_all_v2_exports() {
    let mut inc_id: u32 = 99;
    let mut checksum: u64 = 99;
    let mut edges: u32 = 99;
    let mut cong: f32 = 99.0;
    let mut delayed: u32 = 99;
    let mut delta: i64 = 99;
    let mut count: u32 = 99;
    let mut len: usize = 99;
    let mut buf = [0_u8; 32];
    let mut axes = [0_f32; CULTURE_AXES];

    // SAFETY: All handle pointers are intentionally null; all non-null out params are valid.
    unsafe {
        assert_eq!(eris_cartridge_step_hour_v2(std::ptr::null_mut()), ERIS_ERR_NULL);
        assert_eq!(
            eris_cartridge_report_crash_v2(std::ptr::null_mut(), 0, 0, 1, &mut inc_id),
            ERIS_ERR_NULL
        );
        assert_eq!(inc_id, 0);

        inc_id = 99;
        assert_eq!(
            eris_cartridge_report_road_block(std::ptr::null_mut(), 0, 1, &mut inc_id),
            ERIS_ERR_NULL
        );
        assert_eq!(inc_id, 0);

        inc_id = 99;
        assert_eq!(
            eris_cartridge_report_supply_shortage(std::ptr::null_mut(), 0, 0, 10, &mut inc_id),
            ERIS_ERR_NULL
        );
        assert_eq!(inc_id, 0);

        assert_eq!(
            eris_cartridge_apply_reality_check(std::ptr::null_mut(), 1, 0.5),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_checksum_v2(std::ptr::null(), &mut checksum),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_edge_count(std::ptr::null(), &mut edges),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_edge_congestion(std::ptr::null(), 0, &mut cong),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_delayed_units(std::ptr::null(), &mut delayed),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_ledger_delta_cents(std::ptr::null(), &mut delta),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_active_meme_count(std::ptr::null(), 0, &mut count),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_active_meme_headline(
                std::ptr::null(),
                0,
                0,
                buf.as_mut_ptr(),
                buf.len(),
                &mut len,
            ),
            ERIS_ERR_NULL
        );
        assert_eq!(len, 0);
        assert_eq!(
            eris_cartridge_culture_field_for_town(std::ptr::null(), 0, axes.as_mut_ptr()),
            ERIS_ERR_NULL
        );
    }

    // Valid handle with null output pointers must return ERIS_ERR_NULL.
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    // SAFETY: `ptr` is valid and freed at the end of the test.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(8, 2, 100, 100, 100, 50, &mut ptr),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_checksum_v2(ptr, std::ptr::null_mut()), ERIS_ERR_NULL);
        assert_eq!(eris_cartridge_edge_count(ptr, std::ptr::null_mut()), ERIS_ERR_NULL);
        assert_eq!(
            eris_cartridge_edge_congestion(ptr, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(eris_cartridge_delayed_units(ptr, std::ptr::null_mut()), ERIS_ERR_NULL);
        assert_eq!(
            eris_cartridge_ledger_delta_cents(ptr, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_active_meme_count(ptr, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        // Optional `out_incident_id == null` must still succeed for all v2 incident reporters.
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 0, 1, 2, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_road_block(ptr, 2, 3, std::ptr::null_mut()),
            ERIS_OK
        );
        let mut blocked_cong: f32 = 0.0;
        assert_eq!(
            eris_cartridge_edge_congestion(ptr, 2, &mut blocked_cong),
            ERIS_OK
        );
        assert!(
            blocked_cong > 0.9,
            "null out_incident_id road block must still apply congestion, got {blocked_cong}"
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 1, 1, 20, std::ptr::null_mut()),
            ERIS_OK
        );
        let mut shortage_delayed: u32 = 0;
        assert_eq!(
            eris_cartridge_delayed_units(ptr, &mut shortage_delayed),
            ERIS_OK
        );
        assert_eq!(shortage_delayed, 20);
        eris_cartridge_free(ptr);
    }
}

#[test]
fn bounds_towns_and_empty_buckets() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut inc_id: u32 = 77;
    let mut edge_count: u32 = 0;
    let mut cong: f32 = 0.0;
    let mut meme_count: u32 = 99;
    let mut axes = [1.0_f32; CULTURE_AXES];

    // `edges = 2 < towns = 5` leaves towns 2..=4 valid but empty.
    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(2, 5, 1_000, 2_000, 3_000, 40, &mut ptr),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_edge_count(ptr, &mut edge_count), ERIS_OK);
        assert_eq!(edge_count, 2);

        // Valid empty town bucket returns ERIS_OK with 0 memes and zeroed culture field.
        assert_eq!(eris_cartridge_active_meme_count(ptr, 4, &mut meme_count), ERIS_OK);
        assert_eq!(meme_count, 0);
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 4, axes.as_mut_ptr()),
            ERIS_OK
        );
        assert_eq!(axes, [0.0; CULTURE_AXES]);

        // Invalid town IDs return ERIS_ERR_INVALID_TOWN.
        assert_eq!(
            eris_cartridge_active_meme_count(ptr, 5, &mut meme_count),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 5, axes.as_mut_ptr()),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 5, 0, 10, &mut inc_id),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(inc_id, 0);

        // Out-of-bounds edges return ERIS_ERR_OOB_EDGE and clear out_incident_id.
        inc_id = 77;
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 2, 0, 2, &mut inc_id),
            ERIS_ERR_OOB_EDGE
        );
        assert_eq!(inc_id, 0);
        inc_id = 77;
        assert_eq!(
            eris_cartridge_report_road_block(ptr, 99, 2, &mut inc_id),
            ERIS_ERR_OOB_EDGE
        );
        assert_eq!(inc_id, 0);
        inc_id = 77;
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 0, 2, 10, &mut inc_id),
            ERIS_ERR_OOB_EDGE
        );
        assert_eq!(inc_id, 0);
        assert_eq!(eris_cartridge_edge_congestion(ptr, 2, &mut cong), ERIS_ERR_OOB_EDGE);

        eris_cartridge_free(ptr);
    }

    // `towns == 0` is normalized to 1 town matching SimpleRoadGraph::ring.
    let mut one_town: *mut ErisCityCartridge = std::ptr::null_mut();
    // SAFETY: `one_town` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(4, 0, 0, 0, 0, 0, &mut one_town),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_active_meme_count(one_town, 0, &mut meme_count),
            ERIS_OK
        );
        assert_eq!(meme_count, 0);
        assert_eq!(
            eris_cartridge_active_meme_count(one_town, 1, &mut meme_count),
            ERIS_ERR_INVALID_TOWN
        );
        eris_cartridge_free(one_town);
    }
}

#[test]
fn road_block_raises_and_clears_congestion() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut inc_id: u32 = 0;
    let mut before: f32 = -1.0;
    let mut blocked: f32 = -1.0;
    let mut after: f32 = -1.0;

    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 50_000, 50_000, 50_000, 200, &mut ptr),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_edge_congestion(ptr, 3, &mut before), ERIS_OK);
        assert_eq!(before, 0.0);

        assert_eq!(
            eris_cartridge_report_road_block(ptr, 3, 4, &mut inc_id),
            ERIS_OK
        );
        assert!(inc_id > 0);
        assert_eq!(eris_cartridge_edge_congestion(ptr, 3, &mut blocked), ERIS_OK);
        assert!(blocked > 0.9, "expected sharp congestion spike, got {blocked}");

        // One simulated hour (3600s) clears Police roadblock dispatch (ETA 240s).
        assert_eq!(eris_cartridge_step_hour_v2(ptr), ERIS_OK);
        assert_eq!(eris_cartridge_edge_congestion(ptr, 3, &mut after), ERIS_OK);
        assert!(after < blocked && after == 0.0, "expected cleared edge, got {after}");

        eris_cartridge_free(ptr);
    }
}

#[test]
fn supply_shortage_conserves_stock_and_zero_sum_ledger() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut inc_id: u32 = 0;
    let mut delayed: u32 = 0;
    let mut delta: i64 = -1;

    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(12, 3, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 2, 2, 120, &mut inc_id),
            ERIS_OK
        );
        assert!(inc_id > 0);
        assert_eq!(eris_cartridge_delayed_units(ptr, &mut delayed), ERIS_OK);
        assert_eq!(delayed, 120);
        assert_eq!((*ptr).state.ledger.depot_stock_units, 380);
        assert_eq!(eris_cartridge_ledger_delta_cents(ptr, &mut delta), ERIS_OK);
        assert_eq!(delta, 0);

        // Requesting more than remaining stock must clamp to available stock.
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 2, 2, 10_000, &mut inc_id),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_delayed_units(ptr, &mut delayed), ERIS_OK);
        assert_eq!(delayed, 500);
        assert_eq!((*ptr).state.ledger.depot_stock_units, 0);
        assert_eq!(eris_cartridge_ledger_delta_cents(ptr, &mut delta), ERIS_OK);
        assert_eq!(delta, 0);

        // Advancing one hour resolves Freight dispatches (ETA 600s) and restores stock.
        assert_eq!(eris_cartridge_step_hour_v2(ptr), ERIS_OK);
        assert_eq!(eris_cartridge_delayed_units(ptr, &mut delayed), ERIS_OK);
        assert_eq!(delayed, 0);
        assert_eq!((*ptr).state.ledger.depot_stock_units, 500);
        assert_eq!(eris_cartridge_ledger_delta_cents(ptr, &mut delta), ERIS_OK);
        assert_eq!(delta, 0);

        // Extreme i128 ledger drift saturates cleanly to i64::MAX / i64::MIN.
        (*ptr).state.ledger.city_treasury_cents = i64::MAX;
        (*ptr).state.ledger.merchants_cents = i64::MAX;
        assert_eq!(eris_cartridge_ledger_delta_cents(ptr, &mut delta), ERIS_OK);
        // Delta here is ~2*i64::MAX - 230_000 > i64::MAX.
        assert_eq!(delta, i64::MAX);

        (*ptr).state.ledger.initial_total_cents = i128::from(i64::MAX) * 2;
        (*ptr).state.ledger.city_treasury_cents = i64::MIN;
        (*ptr).state.ledger.merchants_cents = i64::MIN;
        assert_eq!(eris_cartridge_ledger_delta_cents(ptr, &mut delta), ERIS_OK);
        assert_eq!(delta, i64::MIN);

        eris_cartridge_free(ptr);
    }
}

#[test]
fn headline_sizing_probe_utf8_copy_and_reality_check_flips_culture() {
    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut inc_id: u32 = 0;
    let mut meme_count: u32 = 0;
    let mut req_len: usize = 0;
    let mut before_axes = [0_f32; CULTURE_AXES];
    let mut after_axes = [0_f32; CULTURE_AXES];

    // SAFETY: `ptr` is uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );
        // Edge 1 belongs to town `1 % 4 == 1`.
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 1, 7, 3, &mut inc_id),
            ERIS_OK
        );
        assert_eq!(eris_cartridge_active_meme_count(ptr, 1, &mut meme_count), ERIS_OK);
        assert_eq!(meme_count, 1);

        // Sizing probe with null buffer reports exact UTF-8 byte length.
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                0,
                std::ptr::null_mut(),
                0,
                &mut req_len,
            ),
            ERIS_ERR_BUFFER_TOO_SMALL
        );
        assert!(req_len > 0);

        // Too-small non-null buffer still writes required length.
        let mut tiny = vec![0_u8; req_len - 1];
        let mut reported: usize = 0;
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                0,
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut reported,
            ),
            ERIS_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(reported, req_len);

        // Null buffer with sufficient capacity for non-empty headline returns ERIS_ERR_NULL.
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                0,
                std::ptr::null_mut(),
                req_len,
                &mut reported,
            ),
            ERIS_ERR_NULL
        );
        assert_eq!(reported, req_len);

        // Exact buffer succeeds and matches the stored UTF-8 headline byte-for-byte.
        let mut exact = vec![0_u8; req_len];
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                0,
                exact.as_mut_ptr(),
                exact.len(),
                &mut reported,
            ),
            ERIS_OK
        );
        assert_eq!(reported, req_len);
        let decoded = std::str::from_utf8(&exact[..reported]).expect("valid UTF-8 headline");
        let expected = (*ptr).state.media.active_in(1)[0].headline.as_str();
        assert_eq!(decoded, expected);

        // Null `out_len` is permitted when buffer fits.
        let mut exact_no_len = vec![0_u8; req_len];
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                0,
                exact_no_len.as_mut_ptr(),
                exact_no_len.len(),
                std::ptr::null_mut(),
            ),
            ERIS_OK
        );
        assert_eq!(exact_no_len, exact);

        // Out-of-range index returns ERIS_ERR_NOT_FOUND; invalid town returns ERIS_ERR_INVALID_TOWN.
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                1,
                1,
                exact.as_mut_ptr(),
                exact.len(),
                &mut reported,
            ),
            ERIS_ERR_NOT_FOUND
        );
        assert_eq!(reported, 0);
        reported = 123;
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                4,
                0,
                exact.as_mut_ptr(),
                exact.len(),
                &mut reported,
            ),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(reported, 0);

        // Empty headline succeeds even with null buffer and zero capacity.
        assert!((*ptr)
            .state
            .media
            .broadcast(0, MemeKind::Rumor, OutletKind::Radio, u32::MAX, "")
            .is_some());
        let mut empty_len: usize = 99;
        assert_eq!(
            eris_cartridge_active_meme_headline(
                ptr,
                0,
                0,
                std::ptr::null_mut(),
                0,
                &mut empty_len,
            ),
            ERIS_OK
        );
        assert_eq!(empty_len, 0);

        // Reality check validation & culture field sign flip using the public C-ABI meme ID getter.
        let mut meme_id = 0_u32;
        assert_eq!(
            eris_cartridge_active_meme_id(std::ptr::null(), 1, 0, &mut meme_id),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_active_meme_id(ptr, 1, 0, std::ptr::null_mut()),
            ERIS_ERR_NULL
        );
        assert_eq!(
            eris_cartridge_active_meme_id(ptr, 99, 0, &mut meme_id),
            ERIS_ERR_INVALID_TOWN
        );
        assert_eq!(
            eris_cartridge_active_meme_id(ptr, 1, 99, &mut meme_id),
            ERIS_ERR_NOT_FOUND
        );
        assert_eq!(
            eris_cartridge_active_meme_id(ptr, 1, 0, &mut meme_id),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 1, before_axes.as_mut_ptr()),
            ERIS_OK
        );
        assert!(before_axes[0] > 0.0, "fresh alert should have positive danger axis");

        assert_eq!(
            eris_cartridge_apply_reality_check(ptr, meme_id, f32::NAN),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_cartridge_apply_reality_check(ptr, meme_id, f32::INFINITY),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_cartridge_apply_reality_check(ptr, meme_id, f32::NEG_INFINITY),
            ERIS_ERR_INVALID_VALUE
        );
        assert_eq!(
            eris_cartridge_apply_reality_check(ptr, 999_999, 0.5),
            ERIS_ERR_NOT_FOUND
        );
        assert_eq!(
            eris_cartridge_apply_reality_check(ptr, 999_999, f32::NAN),
            ERIS_ERR_INVALID_VALUE
        );

        // Contradiction 1.0 drives sentiment from +0.85 to -0.30, flipping the culture field negative.
        assert_eq!(eris_cartridge_apply_reality_check(ptr, meme_id, 1.0), ERIS_OK);
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 1, after_axes.as_mut_ptr()),
            ERIS_OK
        );
        assert!(after_axes[0] < 0.0, "contradicted alert should flip danger axis negative");
        assert!(after_axes[6] < 0.0, "contradicted alert should flip trust axis negative");
        assert!(after_axes[7] < 0.0, "contradicted alert should flip local axis negative");

        let weights = [1.0_f32; CULTURE_AXES];
        let eval_before = eris_culture_eval_8(before_axes.as_ptr(), weights.as_ptr());
        let eval_after = eris_culture_eval_8(after_axes.as_ptr(), weights.as_ptr());
        assert!(eval_before > 0.0 && eval_after < 0.0);

        eris_cartridge_free(ptr);
    }
}

#[test]
fn v1_and_v2_checksum_and_lifecycle_parity() {
    let c1 = eris_cartridge_new(32, 4, 100_000, 50_000, 80_000, 500);
    assert!(!c1.is_null());

    let mut c2: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut h1_v2: u64 = 0;
    let mut h2_v2: u64 = 0;
    let mut inc2: u32 = 0;

    // SAFETY: Both `c1` and `c2` are uniquely owned here and freed before returning.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(32, 4, 100_000, 50_000, 80_000, 500, &mut c2),
            ERIS_OK
        );
        assert!(!c2.is_null());

        let inc1 = eris_cartridge_report_crash(c1, 7, 3, 3);
        assert_eq!(eris_cartridge_report_crash_v2(c2, 7, 3, 3, &mut inc2), ERIS_OK);
        assert!(inc1 > 0);
        assert_eq!(inc1, inc2);

        for _ in 0..6 {
            assert_eq!(eris_cartridge_step_hour(c1), 1);
            assert_eq!(eris_cartridge_step_hour_v2(c2), ERIS_OK);
        }

        let h1 = eris_cartridge_checksum(c1);
        let h2 = eris_cartridge_checksum(c2);
        assert_eq!(eris_cartridge_checksum_v2(c1, &mut h1_v2), ERIS_OK);
        assert_eq!(eris_cartridge_checksum_v2(c2, &mut h2_v2), ERIS_OK);
        assert_ne!(h1, 0);
        assert_eq!(h1, h2);
        assert_eq!(h1, h1_v2);
        assert_eq!(h2, h2_v2);

        eris_cartridge_free(c1);
        eris_cartridge_free(c2);
    }
}

#[test]
fn culture_eval_8_handles_null_nonfinite_overlap_and_unaligned_pointers() {
    #[repr(align(4))]
    struct Aligned64([u8; 64]);

    let axes: [f32; CULTURE_AXES] = [0.8, -0.4, 0.25, 0.6, -0.2, 0.5, 0.75, -0.1];
    let weights: [f32; CULTURE_AXES] = [1.0, 0.5, 0.25, 0.8, 0.4, 0.6, 0.9, 0.3];
    let expected = CultureField { axes }.eval(&weights);

    // SAFETY: Null pointers are explicitly handled by `eris_culture_eval_8` (returns 0.0);
    // non-null pointers refer to valid 8-lane `[f32; CULTURE_AXES]` arrays.
    unsafe {
        assert_eq!(eris_culture_eval_8(std::ptr::null(), weights.as_ptr()), 0.0);
        assert_eq!(eris_culture_eval_8(axes.as_ptr(), std::ptr::null()), 0.0);
        assert_eq!(eris_culture_eval_8(std::ptr::null(), std::ptr::null()), 0.0);
    }

    // Non-finite (`NaN`, `+inf`, `-inf`) lanes in either input must sanitize to 0.0
    // without poisoning finite lanes.
    let nonfinite_axes: [f32; CULTURE_AXES] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.8,
        -0.4,
        f32::NAN,
        0.5,
        f32::INFINITY,
    ];
    let nonfinite_weights: [f32; CULTURE_AXES] = [
        1.0,
        1.0,
        1.0,
        f32::NAN,
        0.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
    ];
    let expected_nonfinite = CultureField { axes: nonfinite_axes }.eval(&nonfinite_weights);
    let all_nonfinite: [f32; CULTURE_AXES] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::INFINITY,
    ];
    // SAFETY: Each pointer refers to a valid 8-lane `[f32; CULTURE_AXES]` array.
    unsafe {
        let got_nonfinite =
            eris_culture_eval_8(nonfinite_axes.as_ptr(), nonfinite_weights.as_ptr());
        assert!(got_nonfinite.is_finite());
        assert_eq!(got_nonfinite.to_bits(), expected_nonfinite.to_bits());
        assert!((got_nonfinite - (-0.025_f32)).abs() < 1e-6);

        let got_all_nonfinite =
            eris_culture_eval_8(all_nonfinite.as_ptr(), all_nonfinite.as_ptr());
        assert_eq!(got_all_nonfinite, 0.0);
    }

    // Identical (`axes == weights`) and partially overlapping pointers must match safe eval.
    let expected_self = CultureField { axes }.eval(&axes);
    let overlap: [f32; 12] = [
        0.9, -0.3, 0.4, 0.7, 0.5, -0.6, 0.8, 0.2, 0.1, 0.6, 0.3, 0.9,
    ];
    let overlap_a: [f32; CULTURE_AXES] = [
        overlap[0], overlap[1], overlap[2], overlap[3],
        overlap[4], overlap[5], overlap[6], overlap[7],
    ];
    let overlap_w: [f32; CULTURE_AXES] = [
        overlap[4], overlap[5], overlap[6], overlap[7],
        overlap[8], overlap[9], overlap[10], overlap[11],
    ];
    let expected_overlap = CultureField { axes: overlap_a }.eval(&overlap_w);
    // SAFETY: `axes` has 8 readable `f32` lanes; `overlap` has 12 lanes so offsets 0 and 4
    // each provide 8 readable `f32` lanes. Overlapping reads are explicitly permitted.
    unsafe {
        let got_self = eris_culture_eval_8(axes.as_ptr(), axes.as_ptr());
        assert_eq!(got_self.to_bits(), expected_self.to_bits());

        let got_overlap = eris_culture_eval_8(overlap.as_ptr(), overlap.as_ptr().add(4));
        assert_eq!(got_overlap.to_bits(), expected_overlap.to_bits());
    }

    // Genuinely 1-byte misaligned `[u8; 64]` buffers copied via `copy_nonoverlapping`
    // within valid stack allocations must evaluate bit-identically.
    let mut axes_buf = Aligned64([0xCC_u8; 64]);
    let mut weights_buf = Aligned64([0xDD_u8; 64]);
    let lane_bytes = std::mem::size_of::<[f32; CULTURE_AXES]>();
    // SAFETY: `axes_buf.0` and `weights_buf.0` are 64-byte stack arrays with 4-byte aligned
    // bases; offsets 1 and 3 leave 63 and 61 bytes (>= 32 bytes for `[f32; CULTURE_AXES]`)
    // strictly inside each allocation and non-overlapping with the source arrays.
    unsafe {
        let axes_unaligned = axes_buf.0.as_mut_ptr().add(1);
        let weights_unaligned = weights_buf.0.as_mut_ptr().add(3);
        assert_eq!((axes_unaligned as usize) % std::mem::align_of::<f32>(), 1);
        assert_eq!((weights_unaligned as usize) % std::mem::align_of::<f32>(), 3);

        std::ptr::copy_nonoverlapping(axes.as_ptr().cast::<u8>(), axes_unaligned, lane_bytes);
        std::ptr::copy_nonoverlapping(
            weights.as_ptr().cast::<u8>(),
            weights_unaligned,
            lane_bytes,
        );

        let got_unaligned =
            eris_culture_eval_8(axes_unaligned.cast::<f32>(), weights_unaligned.cast::<f32>());
        assert_eq!(got_unaligned.to_bits(), expected.to_bits());

        // Misaligned + identical pointer overlap simultaneously.
        let got_unaligned_self =
            eris_culture_eval_8(axes_unaligned.cast::<f32>(), axes_unaligned.cast::<f32>());
        assert_eq!(got_unaligned_self.to_bits(), expected_self.to_bits());
    }
}

#[test]
fn culture_field_for_town_writes_unaligned_buffer_without_clobber() {
    #[repr(align(4))]
    struct Aligned64([u8; 64]);

    let mut ptr: *mut ErisCityCartridge = std::ptr::null_mut();
    let mut aligned_axes = [0_f32; CULTURE_AXES];
    let mut raw = Aligned64([0xA5_u8; 64]);
    let lane_bytes = std::mem::size_of::<[f32; CULTURE_AXES]>();

    // SAFETY: `ptr` is uniquely owned here and freed before returning; `raw.0` is a 64-byte
    // stack buffer with a 4-byte aligned base so offset 1 leaves 63 writable bytes (>= 32
    // bytes for `[f32; CULTURE_AXES]`) strictly within bounds and disjoint from `ptr`.
    unsafe {
        assert_eq!(
            eris_cartridge_create_v2(16, 4, 100_000, 50_000, 80_000, 500, &mut ptr),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_crash_v2(ptr, 1, 7, 3, std::ptr::null_mut()),
            ERIS_OK
        );
        assert_eq!(
            eris_cartridge_report_supply_shortage(ptr, 1, 1, 40, std::ptr::null_mut()),
            ERIS_OK
        );

        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 1, aligned_axes.as_mut_ptr()),
            ERIS_OK
        );
        assert!(
            aligned_axes.iter().any(|&v| v != 0.0),
            "town 1 culture field should be non-zero after incidents"
        );

        let dst = raw.0.as_mut_ptr().add(1);
        assert_eq!((dst as usize) % std::mem::align_of::<f32>(), 1);
        assert_eq!(
            eris_cartridge_culture_field_for_town(ptr, 1, dst.cast::<f32>()),
            ERIS_OK
        );

        let unaligned_axes: [f32; CULTURE_AXES] = std::ptr::read_unaligned(dst.cast());
        for i in 0..CULTURE_AXES {
            assert_eq!(
                unaligned_axes[i].to_bits(),
                aligned_axes[i].to_bits(),
                "lane {i} mismatch between unaligned and aligned readback"
            );
        }

        eris_cartridge_free(ptr);
    }

    assert_eq!(raw.0[0], 0xA5, "leading guard byte was clobbered");
    assert!(
        raw.0[1 + lane_bytes..].iter().all(|&b| b == 0xA5),
        "trailing guard bytes were clobbered"
    );
}
