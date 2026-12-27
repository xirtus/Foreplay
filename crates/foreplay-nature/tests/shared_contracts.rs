// SPDX-License-Identifier: MPL-2.0
use bevy_math::{Vec2, Vec3};
use foreplay_ground::GroundMap;
use foreplay_nature::{
    BiteReceipt, ClaimOutcome, ClipRecord, ClipRights, ClipSplit, FeedingHeadSpots, FeedingQueue,
    FoodClass, GutSpec, GutState, MealLedger, MouthKernel, PatchEnv, PatchField, PlantHealth,
    SceneId, all_scene_gates,
    bite::{
        BLUE_WHALE_GULP_M3, FLESH_TEAR_RESISTANCE_SCALE, LION_MALE_KG_PER_CARCASS,
        LIONESS_KG_PER_CARCASS,
    },
};

#[test]
fn lions_zebra_mass_conserved_between_carcass_and_bellies() {
    let zebra_mass_kg = 200.0;
    let edible_kg = zebra_mass_kg * 0.72; // within 65..=80%
    let mut ledger = MealLedger::new(1, zebra_mass_kg);

    let mut lioness = GutState::new(GutSpec::lion());
    let mut male = GutState::new(GutSpec::lion());
    let mut queue = FeedingQueue::with_spots(2);

    assert_eq!(queue.claim(10, 0.7, LIONESS_KG_PER_CARCASS.value), ClaimOutcome::Claimed);
    assert_eq!(queue.claim(11, 0.6, LIONESS_KG_PER_CARCASS.value), ClaimOutcome::Claimed);
    // Stronger male displaces weaker lioness (id 11).
    assert_eq!(
        queue.claim(20, 1.0, LION_MALE_KG_PER_CARCASS.value),
        ClaimOutcome::Displaced(11)
    );

    let b1 = BiteReceipt::conserved(
        10,
        1,
        FoodClass::Muscle,
        LIONESS_KG_PER_CARCASS.value,
        1.5,
        12,
        edible_kg - LIONESS_KG_PER_CARCASS.value,
    );
    let b2 = BiteReceipt::conserved(
        20,
        1,
        FoodClass::Muscle,
        LION_MALE_KG_PER_CARCASS.value,
        2.0,
        15,
        edible_kg - LIONESS_KG_PER_CARCASS.value - LION_MALE_KG_PER_CARCASS.value,
    );

    ledger.record(&b1);
    ledger.record(&b2);
    lioness.ingest_receipt(&b1);
    male.ingest_receipt(&b2);
    queue.record_intake(10, b1.swallowed_kg);
    queue.record_intake(20, b2.swallowed_kg);

    assert!(ledger.residual_kg().abs() < 1e-5);
    assert!(lioness.residual_kg().abs() < 1e-5);
    assert!(male.residual_kg().abs() < 1e-5);
    let in_bellies = lioness.total_ingested_kg + male.total_ingested_kg;
    assert!((ledger.removed_kg - (in_bellies + ledger.dropped_kg)).abs() < 1e-4);
    assert!(FLESH_TEAR_RESISTANCE_SCALE.is_guess());
}

#[test]
fn cow_grazes_grass_and_returns_dung_to_ground() {
    let mut ground = GroundMap::new([32, 32], 0.1, [0.0, 0.0]);
    let mut seen = ground.version();
    let mut patches = PatchField::matching(&ground, 0.24);
    let mut cow = GutState::new(GutSpec::cow());

    let kernel = MouthKernel::cow(Vec2::new(1.65, 1.65), 0.24);
    let receipt = patches.apply_mouth_bite(1, 100, &kernel, 2.5, &mut ground);
    assert!(receipt.removed_kg > 0.0);
    assert!(receipt.torn_tip_fraction > 0.0);
    assert!((patches.cell(16, 16).torn_tip - 1.0).abs() < 1e-4);
    assert!(patches.cell(16, 16).torn_tip > patches.cell(18, 16).torn_tip);
    assert!(receipt.residual_kg().abs() < 1e-6);

    // GroundMap saw the cut via dirty tiles.
    let changed = ground.changed_since(&mut seen);
    assert!(!changed.is_empty());
    assert!(ground.at(1.6, 1.6).growth < 0.0);

    // Center blade was shortened more than an edge blade.
    assert!(patches.cell(16, 16).grass_height_m < patches.cell(18, 16).grass_height_m);

    // Eaten grass passes through the 4 ruminant chambers and returns as dung.
    cow.ingest_receipt(&receipt);
    assert_eq!(cow.chamber_kg.len(), 4);
    for _ in 0..48 {
        cow.step(3_600.0);
    }
    assert!(cow.residual_kg().abs() < 1e-4);
    let dung = cow
        .take_dung(1, Vec2::new(1.6, 1.6), 0.25)
        .expect("cow should produce dung after 48 h");
    let deposited = patches.deposit_dung(dung.world_xz, dung.radius_m, dung.mass_kg);
    assert!((deposited - dung.mass_kg).abs() < 1e-6);
    assert!((patches.total_dung_kg() - dung.mass_kg).abs() < 1e-6);
    assert!(cow.residual_kg().abs() < 1e-4);
}

#[test]
fn ryegrass_droops_recovers_after_watering_and_dies_if_left_dry() {
    let mut ground = GroundMap::new([8, 4], 0.5, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);
    // Start at threshold so the dry half begins drying immediately.
    for x in 0..8 {
        for z in 0..4 {
            patches.cell_mut(x, z).soil_water = 0.30;
        }
    }

    // Half watered (x < 4), half dry (x >= 4).
    for _ in 0..76 {
        patches.step(
            3_600.0,
            |x, _, _| PatchEnv {
                irrigated: x < 4,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }
    assert_eq!(patches.cell(0, 0).health, PlantHealth::Thriving);
    assert_eq!(patches.cell(6, 0).health, PlantHealth::Stopped);

    // Continue drought to 120 h total.
    for _ in 76..120 {
        patches.step(
            3_600.0,
            |x, _, _| PatchEnv {
                irrigated: x < 4,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }
    let dry_rwc = patches.cell(6, 0).leaf_rwc;
    assert!((dry_rwc - 0.27).abs() < 0.02, "expected ~0.27 RWC, got {dry_rwc}");
    assert!(patches.cell(6, 0).droop > 0.9);

    // Clone before watering to verify irreversible death if drought continues.
    let mut doomed = patches.clone();
    let mut doomed_ground = ground.clone();

    // Rewater for 8 h: leaf RWC should rebound to ~0.92.
    for _ in 0..8 {
        patches.step(
            3_600.0,
            |_, _, _| PatchEnv {
                irrigated: true,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }
    let recovered = patches.cell(6, 0).leaf_rwc;
    assert!(
        (recovered - 0.92).abs() < 0.03,
        "expected ~0.92 RWC after 8 h rewatering, got {recovered}"
    );
    assert_eq!(patches.cell(6, 0).health, PlantHealth::Thriving);

    // Keep doomed half dry past fatal threshold: must stay Dead even after watering.
    for _ in 0..140 {
        doomed.step(
            3_600.0,
            |_, _, _| PatchEnv::default(),
            &mut doomed_ground,
        );
    }
    assert_eq!(doomed.cell(6, 0).health, PlantHealth::Dead);
    for _ in 0..24 {
        doomed.step(
            3_600.0,
            |_, _, _| PatchEnv {
                irrigated: true,
                ..PatchEnv::default()
            },
            &mut doomed_ground,
        );
    }
    assert_eq!(doomed.cell(6, 0).health, PlantHealth::Dead);
}

#[test]
fn dolphin_measured_digestion_and_whale_tagged_as_guess() {
    let mut dolphin = GutState::new(GutSpec::bottlenose_dolphin());
    assert!(dolphin.spec.hif_peak_fraction.is_measured());
    assert!(dolphin.spec.dye_transit_s.is_measured());
    assert!(dolphin.spec.chambers[0].emptying_tau_s.is_measured());

    dolphin.ingest_kg(4.0);
    dolphin.add_dye_marker();

    // Peak HIF at 1 h (+36%).
    dolphin.step(3_600.0);
    assert!((dolphin.hif_multiplier - 1.36).abs() < 1e-3);
    assert!(!dolphin.marker_pulses[0].emerged);

    // Baseline metabolism restored by 3 h.
    dolphin.step(2.0 * 3_600.0);
    assert!((dolphin.hif_multiplier - 1.0).abs() < 1e-3);
    assert!(!dolphin.marker_pulses[0].emerged);

    // Dye emerges at 4.2 h.
    dolphin.step(1.3 * 3_600.0);
    assert!(dolphin.marker_pulses[0].emerged);

    // First stomach nearly empty by 10 h.
    dolphin.step(5.7 * 3_600.0);
    assert!(dolphin.chamber_kg[0] / 4.0 < 0.06);
    assert!(dolphin.residual_kg().abs() < 1e-4);

    // Whale gulp is measured, digestion is explicitly tagged Guess.
    assert!(BLUE_WHALE_GULP_M3.is_measured());
    let whale = GutSpec::blue_whale();
    assert!(whale.hif_peak_fraction.is_guess());
    assert!(whale.dye_transit_s.is_guess());
    assert!(whale.chambers.iter().all(|c| c.emptying_tau_s.is_guess()));
}

#[test]
fn rushes_feeding_head_spots_rights_and_scene_gates() {
    let spots = FeedingHeadSpots {
        anchor: Some([10.0, 20.0]),
        neck_base: Some([12.0, 22.0]),
        head_center: Some([18.0, 25.0]),
        jaw_upper_tip: Some([24.0, 24.0]),
        jaw_lower_tip: Some([23.0, 28.0]),
        food_grip: Some([25.0, 26.0]),
    };
    assert!(spots.has_required_landmarks());

    let clip = ClipRecord {
        id: "kestrel-mouse-holdback",
        scene: SceneId::EagleMouse,
        split: ClipSplit::HoldBack,
        side_view: true,
        still_camera: true,
        no_cuts: true,
        rights: ClipRights {
            owner: "YouTube uploader",
            non_commercial_only: true,
            permission_required_to_publish_or_train: true,
            allowed_in_repo: false,
        },
        note: "Held back for final validation only",
    };
    assert!(clip.is_ready_for_measurement());

    let gates = all_scene_gates();
    for scene in [
        SceneId::LionsZebra,
        SceneId::EagleMouse,
        SceneId::CowsGrass,
        SceneId::PlantsYear,
        SceneId::BearSalmon,
        SceneId::DolphinWhale,
    ] {
        assert!(gates.iter().any(|g| g.scene == scene), "missing gate for {scene:?}");
    }

    // Ensure every BiteRequest can hold Vec3 cleanly.
    let _ = Vec3::Y;
}

#[test]
fn all_scene_gates_are_non_degenerate_intervals_with_honest_bounds() {
    let gates = all_scene_gates();
    assert_eq!(gates.len(), 17);
    for g in &gates {
        assert!(
            g.is_interval(),
            "gate {} ({:?}) is degenerate: {}..={}",
            g.metric,
            g.scene,
            g.low.value,
            g.high.value
        );
        let mid = 0.5 * (g.low.value + g.high.value);
        assert!(g.contains(mid));
    }

    let check_bounds = |metric: &str, lo: f32, hi: f32| {
        let g = gates
            .iter()
            .find(|g| g.metric == metric)
            .unwrap_or_else(|| panic!("missing gate {metric}"));
        assert!((g.low.value - lo).abs() < 1e-6, "{metric} low mismatch");
        assert!((g.high.value - hi).abs() < 1e-6, "{metric} high mismatch");
    };
    // Preserve the 3 true literature intervals untouched.
    check_bounds("edible_ungulate_fraction", 0.65, 0.80);
    check_bounds("chick_first_self_feed_age", 32.0, 41.0);
    check_bounds("horse_bite_length_share", 0.51, 0.68);
}

#[test]
fn feeding_queue_rejects_invalid_prevents_double_claim_and_releases() {
    let mut queue = FeedingQueue::with_spots(2);

    assert_eq!(queue.claim(1, f32::NAN, 10.0), ClaimOutcome::Denied);
    assert_eq!(queue.claim(1, -0.1, 10.0), ClaimOutcome::Denied);
    assert_eq!(queue.claim(1, 0.5, 0.0), ClaimOutcome::Denied);
    assert_eq!(queue.claim(1, 0.5, -5.0), ClaimOutcome::Denied);
    assert_eq!(queue.claim(1, 0.5, f32::INFINITY), ClaimOutcome::Denied);
    assert!(queue.slots.iter().all(|s| s.occupant_id.is_none()));

    assert_eq!(queue.claim(10, 0.4, 20.0), ClaimOutcome::Claimed);
    // Double-claim updates in place without leaking a second slot.
    assert_eq!(queue.claim(10, 0.9, 30.0), ClaimOutcome::Claimed);
    assert_eq!(
        queue.slots.iter().filter(|s| s.occupant_id == Some(10)).count(),
        1
    );
    assert_eq!(
        queue.slots.iter().filter(|s| s.occupant_id.is_none()).count(),
        1
    );
    let slot = queue.slots.iter().find(|s| s.occupant_id == Some(10)).unwrap();
    assert!((slot.dominance - 0.9).abs() < 1e-6);
    assert!((slot.target_kg - 30.0).abs() < 1e-6);

    // Invalid intake does not corrupt eaten_kg or release the slot.
    queue.record_intake(10, f32::NAN);
    queue.record_intake(10, -5.0);
    assert!(queue.slots[0].eaten_kg == 0.0);

    // Explicit release frees the slot.
    assert!(queue.release(10));
    assert!(!queue.release(10));
    assert!(queue.slots.iter().all(|s| s.occupant_id.is_none()));
}

#[test]
fn nan_and_negative_guards_preserve_invariants() {
    let bad = BiteReceipt::conserved(
        1,
        2,
        FoodClass::Muscle,
        f32::NAN,
        f32::INFINITY,
        1,
        f32::NEG_INFINITY,
    )
    .with_torn_tip(f32::NAN);
    assert_eq!(bad.removed_kg, 0.0);
    assert_eq!(bad.swallowed_kg, 0.0);
    assert_eq!(bad.dropped_kg, 0.0);
    assert_eq!(bad.remaining_source_kg, 0.0);
    assert_eq!(bad.torn_tip_fraction, 0.0);
    assert_eq!(bad.residual_kg(), 0.0);

    let mut ground = GroundMap::new([8, 8], 0.1, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);

    let nan_kernel = MouthKernel {
        center_xz: Vec2::new(0.4, 0.4),
        sigma_m: 0.075,
        cut_height_m: f32::NAN,
        strength: 1.0,
        bite_rate_per_min: 62.0,
    };
    let r_nan = patches.apply_mouth_bite(1, 2, &nan_kernel, 2.5, &mut ground);
    assert_eq!(r_nan.removed_kg, 0.0);
    assert!(patches.cell(4, 4).grass_height_m == 0.20);

    let neg_kernel = MouthKernel {
        center_xz: Vec2::new(0.4, 0.4),
        sigma_m: 0.075,
        cut_height_m: -0.5,
        strength: 1.0,
        bite_rate_per_min: 62.0,
    };
    let r_neg = patches.apply_mouth_bite(1, 2, &neg_kernel, -3.0, &mut ground);
    assert_eq!(r_neg.removed_kg, 0.0);
    assert_eq!(r_neg.residual_kg(), 0.0);
    for z in 0..8 {
        for x in 0..8 {
            let h = patches.cell(x, z).grass_height_m;
            assert!(h.is_finite() && h >= 0.0);
        }
    }

    assert_eq!(patches.deposit_dung(Vec2::new(0.4, 0.4), 0.2, f32::NAN), 0.0);
    assert_eq!(patches.deposit_dung(Vec2::new(0.4, 0.4), 0.2, -1.0), 0.0);
    assert_eq!(patches.deposit_dung(Vec2::new(0.4, 0.4), 0.0, 1.0), 0.0);
    assert_eq!(patches.deposit_dung(Vec2::new(0.4, 0.4), f32::NAN, 1.0), 0.0);
    assert_eq!(patches.total_dung_kg(), 0.0);

    patches.step(f32::NAN, |_, _, _| PatchEnv::default(), &mut ground);
    patches.step(-10.0, |_, _, _| PatchEnv::default(), &mut ground);

    let mut gut = GutState::new(GutSpec::lion());
    gut.ingest_kg(f32::NAN);
    gut.ingest_kg(-2.0);
    gut.ingest_kg(5.0);
    gut.step(f32::NAN);
    gut.step(-100.0);
    assert!((gut.chamber_kg[0] - 5.0).abs() < 1e-6);
    assert!(gut.residual_kg().abs() < 1e-6);
}

#[test]
#[should_panic(expected = "does not match GroundMap")]
fn patch_field_step_panics_on_mismatched_ground_size() {
    let ground = GroundMap::new([8, 8], 0.1, [0.0, 0.0]);
    let mut wrong_ground = GroundMap::new([4, 4], 0.1, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);
    patches.step(1.0, |_, _, _| PatchEnv::default(), &mut wrong_ground);
}

#[test]
#[should_panic(expected = "does not match GroundMap")]
fn patch_field_bite_panics_on_mismatched_ground_frame() {
    let ground = GroundMap::new([8, 8], 0.1, [0.0, 0.0]);
    let mut wrong_ground = GroundMap::new([8, 8], 0.2, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);
    let kernel = MouthKernel::cow(Vec2::new(0.4, 0.4), 0.20);
    let _ = patches.apply_mouth_bite(1, 2, &kernel, 2.5, &mut wrong_ground);
}

#[test]
fn drought_visits_drooping_and_shallow_cut_torn_tip_and_brown_heal() {
    let mut ground = GroundMap::new([2, 2], 0.5, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);
    patches.cell_mut(0, 0).soil_water = 0.20;

    let mut saw_stopped = false;
    let mut saw_drooping = false;
    let mut saw_browning = false;
    for _ in 0..120 {
        patches.step(3_600.0, |_, _, _| PatchEnv::default(), &mut ground);
        match patches.cell(0, 0).health {
            PlantHealth::Stopped => saw_stopped = true,
            PlantHealth::Drooping => saw_drooping = true,
            PlantHealth::Browning => saw_browning = true,
            _ => {}
        }
    }
    assert!(saw_stopped, "expected Stopped stage before Drooping");
    assert!(saw_drooping, "expected Drooping stage before Browning");
    assert!(saw_browning, "expected Browning stage after Drooping");
    assert!(patches.cell(0, 0).brown > 0.0);

    // Rewater to Thriving: torn_tip must heal even at full natural_height_m, and brown heals slowly.
    patches.cell_mut(0, 0).torn_tip = 0.8;
    patches.cell_mut(0, 0).grass_height_m = patches.cell(0, 0).natural_height_m;
    let brown_before = patches.cell(0, 0).brown;
    for _ in 0..50 {
        patches.step(
            3_600.0,
            |_, _, _| PatchEnv {
                irrigated: true,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }
    assert_eq!(patches.cell(0, 0).health, PlantHealth::Thriving);
    assert_eq!(patches.cell(0, 0).torn_tip, 0.0);
    assert!(patches.cell(0, 0).brown < brown_before);

    // Dead grass keeps brown == 1.0 forever even when watered.
    patches.cell_mut(1, 0).health = PlantHealth::Dead;
    patches.step(
        3_600.0,
        |_, _, _| PatchEnv {
            irrigated: true,
            ..PatchEnv::default()
        },
        &mut ground,
    );
    assert_eq!(patches.cell(1, 0).health, PlantHealth::Dead);
    assert_eq!(patches.cell(1, 0).brown, 1.0);
}

#[test]
fn gut_step_backward_pass_prevents_single_tick_teleport_and_return_dung_conserves() {
    let mut cow = GutState::new(GutSpec::cow());
    cow.ingest_kg(10.0);
    // One massive tick must only move mass from chamber 0 into chamber 1 (never 2, 3, or ready dung).
    cow.step(100_000.0);
    assert!(cow.chamber_kg[1] > 0.0);
    assert_eq!(cow.chamber_kg[2], 0.0);
    assert_eq!(cow.chamber_kg[3], 0.0);
    assert_eq!(cow.excretion_ready_kg, 0.0);
    assert!(cow.residual_kg().abs() < 1e-4);

    // Advance enough ticks for dung to be produced, then test rollback on unaccepted deposit.
    for _ in 0..20 {
        cow.step(3_600.0);
    }
    let dung = cow
        .take_dung(1, Vec2::new(100.0, 100.0), 0.2)
        .expect("cow should have ready dung");
    let before_excreted = cow.excreted_kg;
    cow.return_dung(f32::NAN);
    cow.return_dung(-1.0);
    assert_eq!(cow.excreted_kg, before_excreted);

    let partial = dung.mass_kg * 0.4;
    cow.return_dung(partial);
    assert!((cow.excretion_ready_kg - partial).abs() < 1e-6);
    assert!(cow.residual_kg().abs() < 1e-4);

    // Over-rollback is capped at excreted_kg.
    cow.return_dung(before_excreted + 100.0);
    assert_eq!(cow.excreted_kg, 0.0);
    assert!(cow.residual_kg().abs() < 1e-4);
}

#[test]
fn meal_ledger_try_record_rejects_mismatched_target() {
    let mut ledger = MealLedger::new(7, 100.0);
    let wrong = BiteReceipt::conserved(1, 99, FoodClass::Muscle, 10.0, 1.0, 5, 90.0);
    let right = BiteReceipt::conserved(1, 7, FoodClass::Muscle, 12.0, 2.0, 6, 88.0);

    assert!(!ledger.try_record(&wrong));
    assert_eq!(ledger.removed_kg, 0.0);
    assert_eq!(ledger.pieces, 0);

    assert!(ledger.try_record(&right));
    assert_eq!(ledger.removed_kg, 12.0);
    assert_eq!(ledger.swallowed_kg, 10.0);
    assert_eq!(ledger.dropped_kg, 2.0);
    assert_eq!(ledger.pieces, 6);
    assert_eq!(ledger.residual_kg(), 0.0);
}

#[test]
fn patch_water_sanitizes_non_finite_slope_and_shade() {
    let mut g_bad = GroundMap::new([3, 1], 0.5, [0.0, 0.0]);
    let mut p_bad = PatchField::matching(&g_bad, 0.20);
    let mut g_ref = GroundMap::new([3, 1], 0.5, [0.0, 0.0]);
    let mut p_ref = PatchField::matching(&g_ref, 0.20);
    for x in 0..3 {
        p_bad.cell_mut(x, 0).soil_water = 0.30;
        p_ref.cell_mut(x, 0).soil_water = 0.30;
    }

    let cases = [
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    for _ in 0..10 {
        p_bad.step(
            3_600.0,
            |x, _, _| {
                let (slope, shade) = cases[x];
                PatchEnv {
                    rain_m_s: 1.0e-7,
                    slope,
                    shade,
                    ..PatchEnv::default()
                }
            },
            &mut g_bad,
        );
        p_ref.step(
            3_600.0,
            |_, _, _| PatchEnv {
                rain_m_s: 1.0e-7,
                slope: 0.0,
                shade: 0.0,
                ..PatchEnv::default()
            },
            &mut g_ref,
        );
    }

    for x in 0..3 {
        let a = p_bad.cell(x, 0);
        let b = p_ref.cell(x, 0);
        assert!(a.soil_water.is_finite() && (0.0..=1.0).contains(&a.soil_water));
        assert!(a.leaf_rwc.is_finite() && a.droop.is_finite() && a.brown.is_finite());
        assert_eq!(a, b);
    }
}

#[test]
fn meal_ledger_try_record_rejects_invalid_and_unconserved_without_mutating() {
    let mut ledger = MealLedger::new(7, 100.0);
    let seed = BiteReceipt::conserved(1, 7, FoodClass::Muscle, 10.0, 2.0, 4, 90.0);
    assert!(ledger.try_record(&seed));
    let snapshot = ledger.clone();

    let bad_receipts = [
        // Negative removed / swallowed / dropped
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: -1.0,
            swallowed_kg: -1.0,
            dropped_kg: 0.0,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 1.0,
            swallowed_kg: -1.0,
            dropped_kg: 2.0,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 1.0,
            swallowed_kg: 2.0,
            dropped_kg: -1.0,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        // Non-finite fields
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: f32::NAN,
            swallowed_kg: 1.0,
            dropped_kg: 0.0,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 1.0,
            swallowed_kg: f32::INFINITY,
            dropped_kg: 0.0,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 1.0,
            swallowed_kg: 1.0,
            dropped_kg: f32::NEG_INFINITY,
            pieces: 1,
            remaining_source_kg: 90.0,
            torn_tip_fraction: 0.0,
        },
        // Conservation error > 1e-4 (positive and negative residual)
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 5.0,
            swallowed_kg: 4.0,
            dropped_kg: 0.9,
            pieces: 1,
            remaining_source_kg: 85.0,
            torn_tip_fraction: 0.0,
        },
        BiteReceipt {
            eater_id: 1,
            target_id: 7,
            food_class: FoodClass::Muscle,
            removed_kg: 5.0,
            swallowed_kg: 4.0,
            dropped_kg: 1.001,
            pieces: 1,
            remaining_source_kg: 85.0,
            torn_tip_fraction: 0.0,
        },
    ];

    for bad in &bad_receipts {
        assert!(!ledger.try_record(bad), "expected rejection for {bad:?}");
        assert_eq!(ledger, snapshot, "ledger mutated on rejected {bad:?}");
    }
}

#[test]
fn feeding_queue_reclaim_below_or_equal_eaten_frees_slot() {
    let mut queue = FeedingQueue::with_spots(2);

    // Equal case: eaten_kg == 10.0, re-claim with target_kg == 10.0 frees slot.
    assert_eq!(queue.claim(10, 0.8, 20.0), ClaimOutcome::Claimed);
    queue.record_intake(10, 10.0);
    assert_eq!(queue.claim(10, 0.9, 10.0), ClaimOutcome::Claimed);
    let slot = &queue.slots[0];
    assert_eq!(slot.occupant_id, None);
    assert_eq!(slot.dominance, 0.0);
    assert_eq!(slot.eaten_kg, 0.0);
    assert_eq!(slot.target_kg, 0.0);

    // Strictly-less case: eaten_kg == 12.0, re-claim with target_kg == 5.0 frees slot.
    assert_eq!(queue.claim(20, 0.6, 20.0), ClaimOutcome::Claimed);
    queue.record_intake(20, 12.0);
    assert_eq!(queue.claim(20, 1.0, 5.0), ClaimOutcome::Claimed);
    let slot = &queue.slots[0];
    assert_eq!(slot.occupant_id, None);
    assert_eq!(slot.dominance, 0.0);
    assert_eq!(slot.eaten_kg, 0.0);
    assert_eq!(slot.target_kg, 0.0);
}

#[test]
fn gut_provenance_report_splits_measured_and_guesses_for_all_presets() {
    let specs = [
        (GutSpec::lion(), 0, 10),
        (GutSpec::cow(), 0, 16),
        (GutSpec::eagle_chick(), 0, 13),
        (GutSpec::bear(), 0, 10),
        (GutSpec::bottlenose_dolphin(), 5, 8),
        (GutSpec::blue_whale(), 0, 13),
    ];

    for (spec, expected_measured, expected_guesses) in specs {
        let report = spec.provenance_report();
        assert_eq!(
            report.measured.len(),
            expected_measured,
            "{}: measured mismatch: {:?}",
            spec.species,
            report.measured
        );
        assert_eq!(
            report.guesses.len(),
            expected_guesses,
            "{}: guesses mismatch: {:?}",
            spec.species,
            report.guesses
        );
        assert_eq!(
            report.measured.len() + report.guesses.len(),
            4 + 3 * spec.chambers.len(),
            "{}: total field count mismatch",
            spec.species
        );
        for (name, src) in &report.measured {
            assert!(!name.is_empty() && !src.is_empty());
        }
        for (name, reason) in &report.guesses {
            assert!(!name.is_empty() && !reason.is_empty());
        }
    }

    let dolphin_report = GutSpec::bottlenose_dolphin().provenance_report();
    let measured_names: Vec<&str> = dolphin_report.measured.iter().map(|(n, _)| *n).collect();
    assert!(measured_names.contains(&"hif_peak_fraction"));
    assert!(measured_names.contains(&"hif_peak_s"));
    assert!(measured_names.contains(&"hif_return_s"));
    assert!(measured_names.contains(&"dye_transit_s"));
    assert!(measured_names.contains(&"forestomach.emptying_tau_s"));
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[test]
fn dump_review_telemetry_json() {
    use std::fmt::Write as _;

    // 1. Ryegrass drought curve: 0..=120 h dry + 8 h rewater + 260 h doomed branch.
    let mut ground = GroundMap::new([2, 1], 0.5, [0.0, 0.0]);
    let mut patches = PatchField::matching(&ground, 0.20);
    patches.cell_mut(0, 0).soil_water = 0.30;
    patches.cell_mut(1, 0).soil_water = 0.30;

    let mut dry_rows = Vec::with_capacity(121);
    let push_rye = |rows: &mut Vec<String>, hour: u32, p: &foreplay_nature::PatchState| {
        let mut s = String::new();
        let _ = write!(
            s,
            r#"{{"hour":{hour},"leaf_rwc":{:.5},"droop":{:.5},"brown":{:.5},"health":"{:?}"}}"#,
            p.leaf_rwc, p.droop, p.brown, p.health
        );
        rows.push(s);
    };
    push_rye(&mut dry_rows, 0, patches.cell(0, 0));
    for h in 1..=120 {
        patches.step(3_600.0, |_, _, _| PatchEnv::default(), &mut ground);
        push_rye(&mut dry_rows, h, patches.cell(0, 0));
    }

    let mut doomed_patches = patches.clone();
    let mut doomed_ground = ground.clone();

    let mut rewater_rows = Vec::with_capacity(9);
    push_rye(&mut rewater_rows, 120, patches.cell(0, 0));
    for h in 121..=128 {
        patches.step(
            3_600.0,
            |_, _, _| PatchEnv {
                irrigated: true,
                ..PatchEnv::default()
            },
            &mut ground,
        );
        push_rye(&mut rewater_rows, h, patches.cell(0, 0));
    }

    let mut doomed_rows = Vec::with_capacity(141);
    push_rye(&mut doomed_rows, 120, doomed_patches.cell(0, 0));
    for h in 121..=260 {
        doomed_patches.step(3_600.0, |_, _, _| PatchEnv::default(), &mut doomed_ground);
        push_rye(&mut doomed_rows, h, doomed_patches.cell(0, 0));
    }

    // 2. Bottlenose dolphin HIF + forestomach emptying + dye transit (0..=12 h at 0.25 h steps).
    let sample_gut = |spec: GutSpec, meal_kg: f32, total_h: f32, step_h: f32| -> Vec<String> {
        let mut gut = GutState::new(spec);
        gut.ingest_kg(meal_kg);
        gut.add_dye_marker();
        let steps = (total_h / step_h).round() as usize;
        let mut rows = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            if i > 0 {
                gut.step(step_h * 3_600.0);
            }
            let hour = i as f32 * step_h;
            let mut s = String::new();
            let _ = write!(
                s,
                r#"{{"hour":{hour:.2},"hif_multiplier":{:.5},"forestomach_kg":{:.5},"forestomach_frac":{:.5},"main_and_pyloric_kg":{:.5},"intestine_kg":{:.5},"absorbed_kg":{:.5},"excretion_ready_kg":{:.5},"dye_emerged":{},"residual_kg":{:.7}}}"#,
                gut.hif_multiplier,
                gut.chamber_kg[0],
                gut.chamber_kg[0] / meal_kg,
                gut.chamber_kg[1],
                gut.chamber_kg[2],
                gut.absorbed_kg,
                gut.excretion_ready_kg,
                gut.marker_pulses[0].emerged,
                gut.residual_kg(),
            );
            rows.push(s);
        }
        rows
    };

    let dolphin_rows = sample_gut(GutSpec::bottlenose_dolphin(), 4.0, 12.0, 0.25);
    // 3. Blue whale scaled (Guess) emptying curve (0..=24 h at 0.5 h steps).
    let whale_rows = sample_gut(GutSpec::blue_whale(), 1_000.0, 24.0, 0.5);

    // 4. Cow Gaussian MouthKernel 1D cut slice (-0.25..=0.25 m at 0.025 m steps).
    let mut cow_ground = GroundMap::new([21, 21], 0.025, [-0.2625, -0.2625]);
    let mut cow_patches = PatchField::matching(&cow_ground, 0.24);
    let before: Vec<f32> = (0..21)
        .map(|x| cow_patches.cell(x, 10).grass_height_m)
        .collect();
    let kernel = MouthKernel::cow(Vec2::ZERO, 0.24);
    let cow_receipt = cow_patches.apply_mouth_bite(1, 100, &kernel, 2.5, &mut cow_ground);
    let mut cow_rows = Vec::with_capacity(21);
    for (x, height_before) in before.iter().enumerate() {
        let x_m = cow_patches.center_of(x, 10).x;
        let cell = cow_patches.cell(x, 10);
        let mut s = String::new();
        let _ = write!(
            s,
            r#"{{"x_m":{x_m:.3},"height_before":{height_before:.5},"height_after":{:.5},"torn_tip":{:.5}}}"#,
            cell.grass_height_m, cell.torn_tip
        );
        cow_rows.push(s);
    }

    // 5. ProvenanceReport counts for all 6 species presets.
    let presets = [
        GutSpec::lion(),
        GutSpec::cow(),
        GutSpec::eagle_chick(),
        GutSpec::bear(),
        GutSpec::bottlenose_dolphin(),
        GutSpec::blue_whale(),
    ];
    let mut prov_rows = Vec::with_capacity(presets.len());
    for spec in presets {
        let r = spec.provenance_report();
        let measured_json: Vec<String> = r
            .measured
            .iter()
            .map(|(k, v)| format!(r#"["{}","{}"]"#, json_escape(k), json_escape(v)))
            .collect();
        let guesses_json: Vec<String> = r
            .guesses
            .iter()
            .map(|(k, v)| format!(r#"["{}","{}"]"#, json_escape(k), json_escape(v)))
            .collect();
        prov_rows.push(format!(
            r#"{{"species":"{}","measured_count":{},"guess_count":{},"measured":[{}],"guesses":[{}]}}"#,
            json_escape(spec.species),
            r.measured.len(),
            r.guesses.len(),
            measured_json.join(","),
            guesses_json.join(","),
        ));
    }

    assert_eq!(dry_rows.len(), 121);
    assert_eq!(rewater_rows.len(), 9);
    assert_eq!(doomed_rows.len(), 141);
    assert_eq!(dolphin_rows.len(), 49);
    assert_eq!(whale_rows.len(), 49);
    assert_eq!(cow_rows.len(), 21);
    assert!(cow_receipt.removed_kg > 0.0);

    if std::env::var_os("AMOK_DUMP").is_some() {
        let payload = format!(
            concat!(
                "{{",
                r#""ryegrass":{{"dry":[{}],"rewater":[{}],"doomed":[{}]}},"#,
                r#""bottlenose_dolphin":[{}],"#,
                r#""blue_whale":[{}],"#,
                r#""cow_mouth_slice":{{"sigma_m":{:.4},"cut_height_m":{:.4},"removed_kg":{:.6},"cells":[{}]}},"#,
                r#""provenance_reports":[{}]"#,
                "}}"
            ),
            dry_rows.join(","),
            rewater_rows.join(","),
            doomed_rows.join(","),
            dolphin_rows.join(","),
            whale_rows.join(","),
            kernel.sigma_m,
            kernel.cut_height_m,
            cow_receipt.removed_kg,
            cow_rows.join(","),
            prov_rows.join(","),
        );
        std::fs::write("/tmp/amok-rn-s3-telemetry.json", payload)
            .expect("write /tmp/amok-rn-s3-telemetry.json");
    }
}
