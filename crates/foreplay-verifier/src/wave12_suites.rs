//! Track E Wave 12: Adversarial Verifier Proptest & Fuzz Suites (`src/wave12_suites.rs`).
//!
//! 4 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 82 -> 86 suites):
//! 1. `prop_skate_hybrid_revert_decay_and_uber_flow_bounds` (`foreplay-physics::skate`)
//! 2. `prop_totk_chemistry_weld_and_1800_tick_recall_exactness` (`foreplay-physics::chemistry_recall`)
//! 3. `prop_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce` (`foreplay-abilities::duel`)
//! 4. `prop_sm64_quarter_steps_and_celeste_rollback_invariants` (`foreplay-core::platformer_precision`)

use std::collections::BTreeSet;

use bevy_math::{Quat, Vec3};
use foreplay_abilities::duel::{
    AirHangState, HitOutcome, PoiseAndHyperarmor, PoiseStagger, SharpnessAndHitlag, SharpnessTier,
};
use foreplay_core::platformer_precision::{
    PlatformerAabbWorld, PlatformerFeelSpec, PlatformerInput, PlatformerPrecisionController,
    RampAxis, RampBox,
};
use foreplay_ir::NodeId;
use foreplay_physics::chemistry_recall::{
    RECALL_MAX_TICKS, RecallCancelBehavior, RecallHistoryRing, RecallMode, RecallSample,
    WeldAssemblyGraph, WeldBodySpec,
};
use foreplay_physics::skate::{
    FlowMeter, RevertWindow, SkateHybridMode, SkateInput, SkateTuning, SkateWorld, Stick2,
    TrickKind, balance_drift_scale,
};

use crate::VerificationReceipt;

// ============================================================================
// Suite 83 (Wave 12.1): Skate Hybrid Revert Decay & Uber Flow Bounds
// ============================================================================

/// Validates that [`RevertWindow`] duration decays monotonically with `revert_count`,
/// [`FlowMeter`] remains strictly finite in `[0.0, 100.0]`, and [`balance_drift_scale`]
/// is always finite and `>= 1.0` across arbitrary tuning and trick sequences.
pub fn check_skate_hybrid_revert_decay_and_uber_flow_bounds(
    base_revert_secs: f32,
    hybrid_mode_idx: u8,
    alpha: f32,
    exponent: f32,
    repeat_count: u32,
    trick_events: &[(u8, f32, f32, f32)],
) -> Result<(), String> {
    let base = base_revert_secs.clamp(0.0, 2.0);
    let mut prev_dur = f32::INFINITY;
    let mut rw = RevertWindow::default();

    for count in 0..=16u32 {
        let d = RevertWindow::window_duration(base, count);
        if !d.is_finite() || d < 0.0 {
            return Err(format!(
                "RevertWindow::window_duration non-finite or < 0: {d}"
            ));
        }
        if d > prev_dur + 1e-6 {
            return Err(format!(
                "RevertWindow duration increased with revert_count={count}: prev={prev_dur}, cur={d}"
            ));
        }
        if base > 0.0 && count > 0 && d >= prev_dur {
            return Err(format!(
                "RevertWindow duration failed to strictly decay at count={count}: prev={prev_dur}, cur={d}"
            ));
        }
        prev_dur = d;

        rw.open(base);
        if (rw.total_secs - d).abs() > 1e-6 {
            return Err(format!(
                "RevertWindow::open total_secs {} != expected {d} at count={count}",
                rw.total_secs
            ));
        }
        if base > 0.0 && !rw.is_open() {
            return Err("RevertWindow should be open when base > 0".into());
        }
        rw.consume_revert();
        if rw.revert_count != count + 1 {
            return Err(format!(
                "RevertWindow::consume_revert count mismatch: {} != {}",
                rw.revert_count,
                count + 1
            ));
        }
        if rw.is_open() {
            return Err("RevertWindow remained open after consume_revert".into());
        }
    }

    // Balance drift scale invariant: always finite and >= 1.0, monotonic in repeat_count.
    let scale = balance_drift_scale(alpha, repeat_count, exponent);
    if !scale.is_finite() || scale < 1.0 {
        return Err(format!(
            "balance_drift_scale({alpha}, {repeat_count}, {exponent}) = {scale} < 1.0"
        ));
    }
    let next_scale = balance_drift_scale(alpha, repeat_count.saturating_add(1), exponent);
    if !next_scale.is_finite() || next_scale < scale {
        return Err(format!(
            "balance_drift_scale not monotonic: {scale} -> {next_scale}"
        ));
    }
    if (balance_drift_scale(
        SkateHybridMode::PureSim.balance_repeat_alpha(),
        repeat_count,
        exponent,
    ) - 1.0)
        .abs()
        > 1e-6
    {
        return Err("PureSim balance_drift_scale must equal 1.0".into());
    }

    // FlowMeter bounds invariant across arbitrary trick credits and Uber Tricky drain steps.
    let tricks = [
        TrickKind::Ollie,
        TrickKind::Nollie,
        TrickKind::Kickflip,
        TrickKind::Heelflip,
        TrickKind::PopShuvit,
        TrickKind::FrontsideShuvit,
        TrickKind::TreFlip,
        TrickKind::LaserFlip,
        TrickKind::Hardflip,
        TrickKind::InwardHeelflip,
    ];
    let mut flow = FlowMeter::new();
    for &(trick_raw, gain_raw, uber_dur_raw, dt_raw) in trick_events {
        let trick = tricks[trick_raw as usize % tricks.len()];
        let gain = gain_raw.clamp(0.0, 120.0);
        let uber_dur = uber_dur_raw.clamp(0.5, 12.0);
        let dt = dt_raw.clamp(0.0, 2.0);

        let _activated = flow.record_clean_trick(trick, gain, uber_dur);
        if !flow.value.is_finite() || flow.value < 0.0 || flow.value > 100.0 {
            return Err(format!(
                "FlowMeter value {} out of [0.0, 100.0] after record_clean_trick",
                flow.value
            ));
        }

        flow.step(dt, uber_dur);
        if !flow.value.is_finite() || flow.value < 0.0 || flow.value > 100.0 {
            return Err(format!(
                "FlowMeter value {} out of [0.0, 100.0] after step",
                flow.value
            ));
        }
        if flow.uber_remaining_secs < 0.0 || !flow.uber_remaining_secs.is_finite() {
            return Err(format!(
                "FlowMeter uber_remaining_secs invalid: {}",
                flow.uber_remaining_secs
            ));
        }
    }

    // Exercise SkateWorld integration in the selected SkateHybridMode.
    let mode = match hybrid_mode_idx % 3 {
        0 => SkateHybridMode::PureSim,
        1 => SkateHybridMode::HybridPro,
        _ => SkateHybridMode::ArcadeCombo,
    };
    let tuning = SkateTuning {
        hybrid_mode: mode,
        revert_base_secs: base.max(0.0),
        ..SkateTuning::default()
    };
    let mut world = SkateWorld::new(tuning);
    world.board.velocity = Vec3::new(0.0, -6.0, 5.0);
    let _ = world.apply_acid_drop(2.0, 0.7);
    if mode != SkateHybridMode::PureSim && base > 0.0 {
        let _ = world.trigger_revert(None);
    }
    for _ in 0..10 {
        let _ = world.step_input_frame(SkateInput {
            left_stick: Stick2::new(0.1, 0.0),
            right_stick: Stick2::new(0.0, -0.35),
            ..SkateInput::default()
        });
        if !world.flow_meter.value.is_finite()
            || world.flow_meter.value < 0.0
            || world.flow_meter.value > 100.0
        {
            return Err(format!(
                "SkateWorld flow_meter.value {} out of [0.0, 100.0]",
                world.flow_meter.value
            ));
        }
    }

    Ok(())
}

pub fn verify_skate_hybrid_revert_decay_and_uber_flow_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let tricks: Vec<(u8, f32, f32, f32)> = (0..16)
            .map(|k| {
                (
                    ((k + i) % 10) as u8,
                    12.0 + ((k * 7 + i) % 45) as f32,
                    2.0 + (k % 6) as f32,
                    0.05 + (k % 5) as f32 * 0.25,
                )
            })
            .collect();
        if check_skate_hybrid_revert_decay_and_uber_flow_bounds(
            0.25 + (i % 5) as f32 * 0.2,
            (i % 3) as u8,
            (i % 4) as f32 * 0.18,
            1.0 + (i % 4) as f32 * 0.35,
            (i % 8) as u32,
            &tricks,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave12_skate_hybrid_revert_decay_and_uber_flow_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 84 (Wave 12.2): TotK Chemistry Weld & 1,800-Tick Recall Exactness
// ============================================================================

fn nid(idx: u32) -> NodeId {
    NodeId::new(idx, 1).expect("valid non-zero NodeId")
}

fn sample_pose_eq(a: &RecallSample, b: &RecallSample) -> bool {
    a.tick == b.tick
        && a.position.x.to_bits() == b.position.x.to_bits()
        && a.position.y.to_bits() == b.position.y.to_bits()
        && a.position.z.to_bits() == b.position.z.to_bits()
        && a.rotation.x.to_bits() == b.rotation.x.to_bits()
        && a.rotation.y.to_bits() == b.rotation.y.to_bits()
        && a.rotation.z.to_bits() == b.rotation.z.to_bits()
        && a.rotation.w.to_bits() == b.rotation.w.to_bits()
        && a.velocity.x.to_bits() == b.velocity.x.to_bits()
        && a.velocity.y.to_bits() == b.velocity.y.to_bits()
        && a.velocity.z.to_bits() == b.velocity.z.to_bits()
        && a.angular_velocity.x.to_bits() == b.angular_velocity.x.to_bits()
        && a.angular_velocity.y.to_bits() == b.angular_velocity.y.to_bits()
        && a.angular_velocity.z.to_bits() == b.angular_velocity.z.to_bits()
}

/// Validates that [`RecallHistoryRing`] rewinds recorded poses in exact reverse order
/// up to `1,800` ticks (`RECALL_MAX_TICKS`) and that [`WeldAssemblyGraph`] composite
/// mass equals the sum of connected body masses (and is conserved under joint breaks).
pub fn check_totk_chemistry_weld_and_1800_tick_recall_exactness(
    record_ticks: usize,
    body_masses: &[f32],
    break_impulse: f32,
) -> Result<(), String> {
    if RECALL_MAX_TICKS != 1800 {
        return Err(format!("RECALL_MAX_TICKS {} != 1800", RECALL_MAX_TICKS));
    }

    // 1. RecallHistoryRing 1,800-tick ring buffer & exact reverse-order rewind.
    let count = record_ticks.clamp(1, 2_200);
    let mut ring = RecallHistoryRing::new();
    let mut recorded = Vec::with_capacity(count);

    for t in 0..count {
        let angle = (t as f32) * 0.031;
        let raw_rot = Quat::from_rotation_y(angle);
        let sample = RecallSample {
            tick: t as u64,
            position: Vec3::new(t as f32 * 0.25, (angle.sin()) * 3.0, (angle.cos()) * 2.0),
            rotation: raw_rot.normalize(),
            velocity: Vec3::new(0.25, angle.cos() * 0.5, -angle.sin() * 0.5),
            angular_velocity: Vec3::new(0.0, 0.031, 0.0),
        };
        ring.record(
            sample.tick,
            sample.position,
            raw_rot,
            sample.velocity,
            sample.angular_velocity,
        );
        recorded.push(sample);
    }

    let expected_retained = count.min(RECALL_MAX_TICKS);
    if ring.len() != expected_retained || ring.len() > RECALL_MAX_TICKS {
        return Err(format!(
            "RecallHistoryRing len {} != expected {expected_retained}",
            ring.len()
        ));
    }

    let retained_slice = &recorded[recorded.len() - expected_retained..];
    if let Some(oldest) = ring.oldest() {
        if !sample_pose_eq(oldest, &retained_slice[0]) {
            return Err("RecallHistoryRing::oldest did not match earliest retained sample".into());
        }
    } else {
        return Err("RecallHistoryRing::oldest returned None on non-empty ring".into());
    }

    if !ring.begin_recall() || ring.mode() != RecallMode::Rewinding {
        return Err("RecallHistoryRing::begin_recall failed".into());
    }

    let latest = ring
        .latest()
        .copied()
        .ok_or_else(|| "RecallHistoryRing::latest missing after begin_recall".to_string())?;
    if !sample_pose_eq(&latest, retained_slice.last().unwrap()) {
        return Err("RecallHistoryRing::latest after begin_recall != last recorded pose".into());
    }

    let mut rewound = Vec::new();
    while let Some(s) = ring.step_rewind() {
        rewound.push(s);
    }

    if retained_slice.len() >= 2 {
        let expected_rev: Vec<RecallSample> = retained_slice[..retained_slice.len() - 1]
            .iter()
            .copied()
            .rev()
            .collect();
        if rewound.len() != expected_rev.len() {
            return Err(format!(
                "RecallHistoryRing rewound {} samples != expected {}",
                rewound.len(),
                expected_rev.len()
            ));
        }
        for (idx, (got, exp)) in rewound.iter().zip(expected_rev.iter()).enumerate() {
            if !sample_pose_eq(got, exp) {
                return Err(format!(
                    "RecallHistoryRing rewind mismatch at step {idx}: got tick {}, expected tick {}",
                    got.tick, exp.tick
                ));
            }
        }
    } else if rewound.len() != 1 || !sample_pose_eq(&rewound[0], &retained_slice[0]) {
        return Err("Single-sample RecallHistoryRing did not rewind exact pose".into());
    }

    if ring.step_rewind().is_some() {
        return Err("RecallHistoryRing did not return None after exhausting history".into());
    }

    let cancel = ring
        .cancel_recall(RecallCancelBehavior::LaunchRewindMomentum)
        .ok_or_else(|| "cancel_recall returned None".to_string())?;
    if ring.mode() != RecallMode::Recording {
        return Err("cancel_recall did not restore RecallMode::Recording".into());
    }
    if !sample_pose_eq(&cancel.final_pose, &retained_slice[0]) {
        return Err("cancel_recall final_pose did not match rewound endpoint".into());
    }

    // 2. WeldAssemblyGraph composite mass == sum of connected body masses.
    let mut graph = WeldAssemblyGraph::new();
    let n_bodies = body_masses.len().clamp(2, 8);
    let mut connected_ids = Vec::with_capacity(n_bodies);
    let mut expected_mass = 0.0f32;

    for i in 0..n_bodies {
        let id = nid((i + 1) as u32);
        let raw_m = body_masses.get(i).copied().unwrap_or(5.0);
        let spec = WeldBodySpec::new(
            id,
            raw_m.clamp(0.05, 500.0),
            Vec3::new(i as f32 * 1.5, (i % 2) as f32 * 0.5, 0.0),
        );
        expected_mass += spec.mass;
        graph.register_body(spec);
        connected_ids.push(id);
    }

    // Register an unconnected island body that must NOT be counted in root's composite mass.
    let isolated_id = nid(999);
    graph.register_body(WeldBodySpec::new(
        isolated_id,
        42.0,
        Vec3::new(50.0, 0.0, 0.0),
    ));

    for i in 0..(connected_ids.len() - 1) {
        let threshold = if i == 0 { 10.0 } else { 100.0 };
        graph
            .attach_at_current_poses(connected_ids[i], connected_ids[i + 1], threshold)
            .map_err(|e| format!("attach_at_current_poses failed: {e}"))?;
    }
    if connected_ids.len() >= 3 {
        // Add a cycle/cross-joint to verify graph traversal never double-counts mass.
        graph
            .attach_at_current_poses(connected_ids[0], connected_ids[2], 100.0)
            .map_err(|e| format!("cross attach failed: {e}"))?;
    }

    let props = graph
        .compute_composite_properties(connected_ids[0])
        .ok_or_else(|| "compute_composite_properties returned None".to_string())?;
    if props.member_count != connected_ids.len() {
        return Err(format!(
            "WeldAssemblyGraph member_count {} != {}",
            props.member_count,
            connected_ids.len()
        ));
    }
    if (props.total_mass - expected_mass).abs() > 1e-3 {
        return Err(format!(
            "WeldAssemblyGraph composite total_mass {} != sum {}",
            props.total_mass, expected_mass
        ));
    }
    if !props.center_of_mass.is_finite()
        || !props.inertia_tensor.x_axis.is_finite()
        || !props.inertia_tensor.y_axis.is_finite()
        || !props.inertia_tensor.z_axis.is_finite()
    {
        return Err("WeldAssemblyGraph produced non-finite CoM or inertia tensor".into());
    }

    // Apply an impact impulse and verify total mass across resulting components is conserved.
    let _broken = graph.apply_impact_impulse(connected_ids[0], Vec3::new(break_impulse, 0.0, 0.0));
    let mut visited = BTreeSet::new();
    let mut split_mass_sum = 0.0f32;
    let mut split_member_count = 0usize;
    for &id in &connected_ids {
        if visited.contains(&id) {
            continue;
        }
        let comp = graph.connected_component(id);
        for &m in &comp {
            visited.insert(m);
        }
        let sub_props = graph.compute_composite_properties(id).ok_or_else(|| {
            "sub-component compute_composite_properties returned None".to_string()
        })?;
        split_mass_sum += sub_props.total_mass;
        split_member_count += sub_props.member_count;
    }
    if split_member_count != connected_ids.len() || (split_mass_sum - expected_mass).abs() > 1e-3 {
        return Err(format!(
            "Post-impact component mass conservation failed: {split_mass_sum} != {expected_mass}"
        ));
    }

    Ok(())
}

pub fn verify_totk_chemistry_weld_and_1800_tick_recall_exactness_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let tick_counts = [1, 2, 17, 64, 600, 1799, 1800, 1801, 2100];
    for i in 0..24usize {
        cases_executed += 1;
        let ticks = tick_counts[i % tick_counts.len()];
        let masses: Vec<f32> = (0..(2 + i % 6))
            .map(|k| 1.5 + ((k * 5 + i) % 30) as f32 * 0.75)
            .collect();
        let impulse = if i % 2 == 0 { 25.0 } else { 5.0 };
        if check_totk_chemistry_weld_and_1800_tick_recall_exactness(ticks, &masses, impulse)
            .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave12_totk_chemistry_weld_and_1800_tick_recall_exactness".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 85 (Wave 12.3): Soulsborne Poise, DMC5 AirHang & MH Sharpness Bounce
// ============================================================================

/// Validates [`SharpnessAndHitlag`] bounce gating (`sharpness * hitzone < bounce_threshold && !has_minds_eye`),
/// Mind's Eye override, [`AirHangState`] gravity scaling while active, and [`PoiseAndHyperarmor`]
/// hyperarmor poise mitigation & stagger invariants.
#[allow(clippy::too_many_arguments)]
pub fn check_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce(
    tier_idx: u8,
    units_remaining: u32,
    raw_attack: f64,
    motion_value: f64,
    hitzone_factor: f64,
    bounce_threshold: f64,
    hang_gravity_scale: f64,
    hang_ticks: u32,
    base_gravity: f64,
    passive_poise: f64,
    incoming_poise_dmg: f64,
    hyperarmor_mult: f64,
    hyperarmor_dr: f64,
) -> Result<(), String> {
    let tiers = [
        SharpnessTier::Red,
        SharpnessTier::Orange,
        SharpnessTier::Yellow,
        SharpnessTier::Green,
        SharpnessTier::Blue,
        SharpnessTier::White,
        SharpnessTier::Purple,
    ];
    let tier = tiers[tier_idx as usize % tiers.len()];
    let units = units_remaining.clamp(1, 60);
    let thresh = bounce_threshold.clamp(0.05, 1.5);
    let hz = hitzone_factor.clamp(0.0, 2.0);

    let mut sharp_no_me = SharpnessAndHitlag::new(tier, units, 40);
    sharp_no_me.bounce_threshold = thresh;
    let mut sharp_with_me = sharp_no_me;

    let eval_no_me = sharp_no_me.evaluate_hit(raw_attack, motion_value, hz, false);
    let eval_with_me = sharp_with_me.evaluate_hit(raw_attack, motion_value, hz, true);

    let expected_pen = tier.raw_multiplier() * hz;
    let should_bounce = expected_pen < thresh;

    if should_bounce {
        if !matches!(eval_no_me.outcome, HitOutcome::Bounced { .. }) {
            return Err(format!(
                "Expected Bounce when pen={expected_pen} < thresh={thresh} without Mind's Eye, got {:?}",
                eval_no_me.outcome
            ));
        }
        if eval_no_me.sharpness_units_lost != sharp_no_me.base_sharpness_cost.saturating_mul(2) {
            return Err("Bounce did not consume double sharpness".into());
        }
    } else if matches!(eval_no_me.outcome, HitOutcome::Bounced { .. }) {
        return Err(format!(
            "Unexpected Bounce when pen={expected_pen} >= thresh={thresh}: {:?}",
            eval_no_me.outcome
        ));
    }

    // Mind's Eye MUST NEVER bounce under any sharpness or hitzone.
    if matches!(eval_with_me.outcome, HitOutcome::Bounced { .. }) {
        return Err(format!(
            "SharpnessAndHitlag bounced with has_minds_eye=true (pen={expected_pen}, thresh={thresh})"
        ));
    }
    if !eval_no_me.final_damage.is_finite()
        || eval_no_me.final_damage < 0.0
        || !eval_with_me.final_damage.is_finite()
        || eval_with_me.final_damage < 0.0
    {
        return Err("SharpnessAndHitlag produced invalid final_damage".into());
    }

    // AirHangState gravity dilation invariant.
    let scale = hang_gravity_scale.clamp(0.0, 1.0);
    let ticks = hang_ticks.clamp(1, 30);
    let mut hang = AirHangState::new(scale, ticks);

    if (hang.gravity_scale() - 1.0).abs() > 1e-9 {
        return Err("Grounded AirHangState gravity_scale != 1.0".into());
    }
    hang.set_airborne(true);
    if (hang.gravity_scale() - 1.0).abs() > 1e-9 {
        return Err("Airborne AirHangState before hit had gravity_scale != 1.0".into());
    }

    hang.on_air_melee_hit();
    for t in 0..ticks {
        if (hang.gravity_scale() - scale).abs() > 1e-9 {
            return Err(format!(
                "AirHangState gravity_scale {} != {scale} at active tick {t}",
                hang.gravity_scale()
            ));
        }
        let eff_g = hang.effective_gravity(base_gravity);
        if (eff_g - base_gravity * scale).abs() > 1e-6 {
            return Err(format!(
                "AirHangState effective_gravity {eff_g} != {}",
                base_gravity * scale
            ));
        }
        hang.step_tick();
    }
    if (hang.gravity_scale() - 1.0).abs() > 1e-9 {
        return Err("AirHangState did not restore gravity_scale == 1.0 after hang expired".into());
    }

    // Landing immediately clears active air hang.
    hang.on_air_melee_hit();
    hang.set_airborne(false);
    if (hang.gravity_scale() - 1.0).abs() > 1e-9 {
        return Err("AirHangState did not reset gravity_scale == 1.0 upon landing".into());
    }

    // PoiseAndHyperarmor bounds & hyperarmor amplification invariant.
    let max_p = passive_poise.clamp(10.0, 200.0);
    let mult = hyperarmor_mult.clamp(1.0, 4.0);
    let dr = hyperarmor_dr.clamp(0.0, 0.9);
    let mut poise =
        PoiseAndHyperarmor::new(max_p, 20, 2.0).with_hyperarmor(Some((2, 12)), mult, dr, 15.0);
    if poise.effective_poise(5) < poise.effective_poise(0) {
        return Err("Hyperarmor window reduced effective_poise below passive poise".into());
    }
    let out = poise.receive_poise_damage(incoming_poise_dmg.clamp(0.0, 300.0), 5);
    if !poise.current.is_finite() || poise.current < 0.0 || poise.current > poise.passive_max {
        return Err(format!(
            "Poise current {} out of [0, passive_max]",
            poise.current
        ));
    }
    if out.stagger != PoiseStagger::None && out.stagger_ticks == 0 {
        return Err("Poise stagger emitted with 0 stagger_ticks".into());
    }

    Ok(())
}

pub fn verify_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..28usize {
        cases_executed += 1;
        if check_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce(
            (i % 7) as u8,
            1 + (i as u32 % 40),
            120.0 + i as f64 * 10.0,
            0.4 + (i % 5) as f64 * 0.25,
            0.05 + (i % 10) as f64 * 0.1,
            0.25,
            0.10 + (i % 5) as f64 * 0.15,
            1 + (i as u32 % 18),
            -9.8,
            30.0 + (i % 6) as f64 * 15.0,
            15.0 + (i % 8) as f64 * 25.0,
            1.5 + (i % 3) as f64 * 0.5,
            0.25,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave12_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 86 (Wave 12.4): SM64 4-Quarter-Steps & Celeste Rollback Invariants
// ============================================================================

fn build_platformer_test_world() -> PlatformerAabbWorld {
    let mut world = PlatformerAabbWorld::new();
    // Main floor slab
    world.add_box(Vec3::new(-40.0, -2.0, -40.0), Vec3::new(40.0, 0.0, 40.0));
    // Wall & step platform
    world.add_box(Vec3::new(4.0, 0.0, -4.0), Vec3::new(6.0, 2.5, 4.0));
    // Overhead ceiling lip for Celeste head-bonk corner nudge
    world.add_box(Vec3::new(-2.0, 2.6, -2.0), Vec3::new(0.2, 3.6, 2.0));
    // Walkable sloped ramp along +X
    world.add_ramp(RampBox {
        min_xz: [-12.0, -3.0],
        max_xz: [-6.0, 3.0],
        base_y: 0.0,
        start_y: 0.0,
        end_y: 1.8,
        axis: RampAxis::PosX,
    });
    world
}

/// Validates that 4-quarter-step movement in [`PlatformerPrecisionController`] produces
/// strictly finite positions/velocities across arbitrary inputs (in both 3D and 2D modes)
/// and that [`PlatformerSnapshot`] capture/restore rollback is bit-exact.
pub fn check_sm64_quarter_steps_and_celeste_rollback_invariants(
    mode_2d: bool,
    dt_s: f32,
    inputs: &[(f32, f32, bool, bool, bool, bool)],
    diverge_inputs: &[(f32, f32, bool, bool, bool, bool)],
) -> Result<(), String> {
    let world = build_platformer_test_world();
    let spec = if mode_2d {
        PlatformerFeelSpec::preset_2d()
    } else {
        PlatformerFeelSpec::preset_3d()
    };
    let dt = dt_s.clamp(0.004, 0.05);

    let mut ctrl = PlatformerPrecisionController::new(spec, Vec3::new(0.0, 0.0, 0.0));
    let snap_t0 = ctrl.capture_snapshot();
    let hash_t0 = snap_t0.state_hash();

    let auth_seq: Vec<PlatformerInput> = inputs
        .iter()
        .map(|&(mx, mz, jp, jh, crouch, dive)| PlatformerInput {
            move_dir: Vec3::new(mx, 0.0, mz),
            jump_pressed: jp,
            jump_held: jh,
            crouch,
            dive_pressed: dive,
        })
        .collect();

    for (idx, inp) in auth_seq.iter().enumerate() {
        let res = ctrl.step(&world, inp, dt);
        if res.sweep_report.quarter_steps_executed != 4 {
            return Err(format!(
                "Expected 4 quarter steps at tick {idx}, got {}",
                res.sweep_report.quarter_steps_executed
            ));
        }
        if !res.pos.is_finite()
            || !res.vel.is_finite()
            || !ctrl.pos.is_finite()
            || !ctrl.vel.is_finite()
        {
            return Err(format!(
                "Non-finite kinematics at tick {idx}: pos={:?}, vel={:?}",
                res.pos, res.vel
            ));
        }
        if mode_2d && ctrl.vel.z != 0.0 {
            return Err(format!("mode_2d leaked vel.z={} at tick {idx}", ctrl.vel.z));
        }
    }

    let expected_end = ctrl.capture_snapshot();
    let expected_hash = expected_end.state_hash();

    // Restore to t0, verify bit-exact equality, run diverging inputs, restore again, and replay.
    ctrl.restore_snapshot(snap_t0);
    let immediate_restored = ctrl.capture_snapshot();
    if !immediate_restored.bit_exact_eq(&snap_t0) || immediate_restored.state_hash() != hash_t0 {
        return Err("Immediate PlatformerSnapshot restore failed bit_exact_eq".into());
    }

    for &(mx, mz, jp, jh, crouch, dive) in diverge_inputs {
        let div_inp = PlatformerInput {
            move_dir: Vec3::new(mx, 0.0, mz),
            jump_pressed: jp,
            jump_held: jh,
            crouch,
            dive_pressed: dive,
        };
        let res = ctrl.step(&world, &div_inp, dt);
        if !res.pos.is_finite() || !res.vel.is_finite() {
            return Err("Divergent input produced non-finite platformer kinematics".into());
        }
    }

    ctrl.restore_snapshot(snap_t0);
    let post_diverge_restored = ctrl.capture_snapshot();
    if !post_diverge_restored.bit_exact_eq(&snap_t0)
        || post_diverge_restored.state_hash() != hash_t0
    {
        return Err("Post-divergence PlatformerSnapshot restore failed bit_exact_eq".into());
    }

    for inp in &auth_seq {
        let _ = ctrl.step(&world, inp, dt);
    }
    let replayed_end = ctrl.capture_snapshot();
    if !replayed_end.bit_exact_eq(&expected_end) || replayed_end.state_hash() != expected_hash {
        return Err(
            "Rollback replay PlatformerSnapshot diverged from bit-exact ground truth".into(),
        );
    }

    Ok(())
}

pub fn verify_sm64_quarter_steps_and_celeste_rollback_invariants_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let auth: Vec<(f32, f32, bool, bool, bool, bool)> = (0..24)
            .map(|k| {
                let a = ((k + i) as f32) * 0.42;
                (
                    a.cos() * 2.0,
                    a.sin() * 2.0,
                    k % 6 == 0,
                    k % 6 < 4,
                    k % 9 == 2,
                    k % 11 == 5,
                )
            })
            .collect();
        let diverge: Vec<(f32, f32, bool, bool, bool, bool)> = (0..10)
            .map(|k| (-1.0, 0.5, k % 2 == 0, true, k % 3 == 0, k == 4))
            .collect();
        if check_sm64_quarter_steps_and_celeste_rollback_invariants(
            i % 2 == 1,
            1.0 / 60.0 + (i % 3) as f32 * 0.004,
            &auth,
            &diverge,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave12_sm64_quarter_steps_and_celeste_rollback_invariants".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 12)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Wave 12.1: Skate hybrid RevertWindow decay, FlowMeter [0, 100], and balance_drift_scale >= 1.0.
        #[test]
        fn prop_skate_hybrid_revert_decay_and_uber_flow_bounds(
            base_revert_secs in 0.0f32..2.0,
            hybrid_mode_idx in 0u8..3,
            alpha in -0.5f32..1.5,
            exponent in 0.1f32..3.0,
            repeat_count in 0u32..12,
            trick_events in prop::collection::vec(
                (0u8..10, 0.0f32..120.0, 0.5f32..12.0, 0.0f32..2.0),
                1..=24,
            ),
        ) {
            let res = check_skate_hybrid_revert_decay_and_uber_flow_bounds(
                base_revert_secs,
                hybrid_mode_idx,
                alpha,
                exponent,
                repeat_count,
                &trick_events,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 12.2: TotK WeldAssemblyGraph composite mass == sum of connected masses & 1,800-tick Recall exactness.
        #[test]
        fn prop_totk_chemistry_weld_and_1800_tick_recall_exactness(
            record_ticks in prop_oneof![1usize..=64, 1795usize..=1850],
            body_masses in prop::collection::vec(0.05f32..250.0, 2..=8),
            break_impulse in 0.0f32..250.0,
        ) {
            let res = check_totk_chemistry_weld_and_1800_tick_recall_exactness(
                record_ticks,
                &body_masses,
                break_impulse,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 12.3: Soulsborne Poise/Hyperarmor, DMC5 AirHang gravity scaling, and MH Sharpness bounce / Mind's Eye.
        #[test]
        fn prop_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce(
            tier_idx in 0u8..7,
            units_remaining in 1u32..=60,
            raw_attack in 0.0f64..1000.0,
            motion_value in 0.0f64..3.0,
            hitzone_factor in 0.0f64..1.5,
            bounce_threshold in 0.05f64..1.5,
            hang_gravity_scale in 0.0f64..1.0,
            hang_ticks in 1u32..=30,
            base_gravity in -30.0f64..-1.0,
            passive_poise in 10.0f64..200.0,
            incoming_poise_dmg in 0.0f64..300.0,
            hyperarmor_mult in 1.0f64..4.0,
            hyperarmor_dr in 0.0f64..0.9,
        ) {
            let res = check_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce(
                tier_idx,
                units_remaining,
                raw_attack,
                motion_value,
                hitzone_factor,
                bounce_threshold,
                hang_gravity_scale,
                hang_ticks,
                base_gravity,
                passive_poise,
                incoming_poise_dmg,
                hyperarmor_mult,
                hyperarmor_dr,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 12.4: SM64 4-quarter-step finite kinematics & Celeste PlatformerSnapshot bit-exact rollback.
        #[test]
        fn prop_sm64_quarter_steps_and_celeste_rollback_invariants(
            mode_2d in any::<bool>(),
            dt_s in 0.004f32..0.05,
            inputs in prop::collection::vec(
                (-5.0f32..5.0, -5.0f32..5.0, any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>()),
                2..=28,
            ),
            diverge_inputs in prop::collection::vec(
                (-5.0f32..5.0, -5.0f32..5.0, any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>()),
                1..=12,
            ),
        ) {
            let res = check_sm64_quarter_steps_and_celeste_rollback_invariants(
                mode_2d,
                dt_s,
                &inputs,
                &diverge_inputs,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
