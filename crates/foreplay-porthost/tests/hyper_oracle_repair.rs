// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Comprehensive integration tests and throughput micro-benchmark for:
//! - `foreplay_porthost::hyper_oracle_repair` (all 12 `DivergenceClass` variants,
//!   multi-fault closed-loop synthesis/verification, and Levenberg-Marquardt parameter auto-tuner)
//! - `foreplay_porthost::hyper_93_registry` (exact 93/93 parity against live `parity.json`,
//!   read-only byte-hash proof, alias & composite sheet resolution)
//! - `hyper_oracle_diff` CLI binary (`--diagnose`, `--verify-repair`, `--parity-matrix`,
//!   and protected `--out` / `--json-out` `parity.json` refusal)

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use foreplay_ir::oracle_trace::{OracleFrame, OracleTrace};
use foreplay_porthost::hyper_93_registry::{
    HYPER_93_PARITY_REGISTRY, HYPER_93_ROW_COUNT, Hyper93AuditMatrix, RowAuditStatus,
    build_parity_93_audit_matrix, lookup_row_spec, resolve_sheet_to_row_ids,
};
use foreplay_porthost::hyper_batch_oracle::{
    BatchDiffTolerance, compare_trace_maps, summarize_parity_coverage_readonly,
};
use foreplay_porthost::hyper_oracle_repair::{
    ChannelKind, DivergenceClass, HYPER_ORACLE_REPAIR_SCHEMA_VERSION, ParamAutoRepairConfig,
    RepairOp, RepairPatch, RepairableTraceHarness, apply_trace_repair, auto_repair_harness_params,
    compute_canonical_frame_digest, diagnose_trace_divergence, extract_divergence_series,
    synthesize_and_verify_repair,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("foreplay_hyper_oracle_repair_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn canonicalize_digests(trace: &mut OracleTrace) {
    for frame in &mut trace.frames {
        frame.state_digest = compute_canonical_frame_digest(frame);
    }
}

fn make_canonical_base_trace(sheet_id: &str, frames: u64) -> OracleTrace {
    let mut trace = OracleTrace::new(sheet_id, 120, 42);
    for tick in 0..frames {
        let t = tick as f64;
        let mut frame = OracleFrame::new(tick, 0)
            .with_scalar("pos_x", 1.0 + 0.5 * t)
            .with_scalar("vel_z", -2.0 + 0.25 * t)
            .with_counter("ammo", 30 - tick as i64)
            .with_tag("grounded");
        if tick == 2 {
            frame = frame
                .with_tag("ads")
                .with_event("attack_hit")
                .with_event("damage_applied")
                .with_event("stamina_spent");
        }
        trace.push_frame(frame);
    }
    canonicalize_digests(&mut trace);
    trace
}

fn write_trace(root: &Path, rel: &str, trace: &OracleTrace) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    let json = trace
        .to_json_canonical()
        .expect("serialize canonical trace");
    fs::write(&full, json).expect("write trace file");
}

// =============================================================================
// 1. All Divergence Classes -> Closed-Loop Diagnosis, Synthesis & Verification
// =============================================================================

#[test]
fn closed_loop_scale_mismatch_cm_to_m_and_rates() {
    // cm <-> m (factor = 100.0) verified strictly at 0-ULP!
    let mut actual = make_canonical_base_trace("sheet_6_hyper_fps", 12);
    let mut expected = actual.clone();
    for frame in &mut expected.frames {
        let x = frame.scalars["pos_x"];
        frame.scalars.insert("pos_x".to_string(), x * 100.0);
    }
    canonicalize_digests(&mut expected);
    canonicalize_digests(&mut actual);

    let receipt = synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(receipt.verified_zero_divergence);
    assert!(receipt.before_divergences > 0);
    assert_eq!(receipt.after_divergences, 0);
    assert_eq!(receipt.after_max_scalar_delta, 0.0);
    assert_eq!(receipt.after_trace_digest, expected.trace_digest());
    assert_eq!(receipt.receipt_digest, receipt.compute_receipt_digest());
    assert!(matches!(
        receipt.diagnosis.primary_class,
        Some(DivergenceClass::ScaleMismatch { factor, max_residual })
            if (factor - 100.0).abs() < 1e-12 && max_residual == 0.0
    ));
    assert!(receipt.patch.ops.iter().any(|op| matches!(
        op,
        RepairOp::ScaleScalar { key, factor } if key == "pos_x" && (*factor - 100.0).abs() < 1e-12
    )));

    // deg <-> rad (factor = 180 / PI) verified cleanly within 1e-11.
    let mut rad_actual = make_canonical_base_trace("sheet_fps_locomotion", 10);
    let mut deg_expected = rad_actual.clone();
    for frame in &mut deg_expected.frames {
        let angle_rad = frame.scalars["pos_x"];
        frame
            .scalars
            .insert("pos_x".to_string(), angle_rad * (180.0 / PI));
    }
    canonicalize_digests(&mut deg_expected);
    canonicalize_digests(&mut rad_actual);

    let deg_receipt = synthesize_and_verify_repair(
        &deg_expected,
        &rad_actual,
        BatchDiffTolerance::new(1e-11, 0.0),
    );
    assert!(deg_receipt.verified_zero_divergence);
    assert!(matches!(
        deg_receipt.diagnosis.primary_class,
        Some(DivergenceClass::ScaleMismatch { factor, .. })
            if (factor - 180.0 / PI).abs() < 1e-9
    ));
}

#[test]
fn closed_loop_offset_bias_and_affine_mismatch() {
    // 1. OffsetBias (+12.5) at strict 0-ULP.
    let mut actual = make_canonical_base_trace("sheet_7_combat_system", 10);
    let mut expected = actual.clone();
    for frame in &mut expected.frames {
        let v = frame.scalars["vel_z"];
        frame.scalars.insert("vel_z".to_string(), v + 12.5);
    }
    canonicalize_digests(&mut expected);
    canonicalize_digests(&mut actual);

    let offset_receipt =
        synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(offset_receipt.verified_zero_divergence);
    assert_eq!(offset_receipt.after_divergences, 0);
    assert!(matches!(
        offset_receipt.diagnosis.primary_class,
        Some(DivergenceClass::OffsetBias { offset, max_residual })
            if (offset - 12.5).abs() < 1e-12 && max_residual == 0.0
    ));

    // 2. AffineMismatch (2.5 * x - 7.0) at strict 0-ULP.
    let mut aff_actual = make_canonical_base_trace("sheet_8_defense_system", 10);
    let mut aff_expected = aff_actual.clone();
    for frame in &mut aff_expected.frames {
        let x = frame.scalars["pos_x"];
        frame.scalars.insert("pos_x".to_string(), 2.5 * x - 7.0);
    }
    canonicalize_digests(&mut aff_expected);
    canonicalize_digests(&mut aff_actual);

    let aff_receipt =
        synthesize_and_verify_repair(&aff_expected, &aff_actual, BatchDiffTolerance::EXACT);
    assert!(aff_receipt.verified_zero_divergence);
    assert_eq!(aff_receipt.after_divergences, 0);
    assert!(matches!(
        aff_receipt.diagnosis.primary_class,
        Some(DivergenceClass::AffineMismatch { scale, offset, max_residual })
            if (scale - 2.5).abs() < 1e-12
                && (offset - (-7.0)).abs() < 1e-12
                && max_residual == 0.0
    ));
}

#[test]
fn closed_loop_clamp_saturation_two_sided_and_one_sided() {
    let raw_vals = [-20.0, -12.0, -10.0, -4.0, 0.0, 6.0, 10.0, 15.0, 30.0];
    let mut actual = OracleTrace::new("sheet_5_survival_vitals", 120, 7);
    let mut expected = OracleTrace::new("sheet_5_survival_vitals", 120, 7);
    for (idx, &v) in raw_vals.iter().enumerate() {
        actual.push_frame(OracleFrame::new(idx as u64, 0).with_scalar("stamina_delta", v));
        expected.push_frame(
            OracleFrame::new(idx as u64, 0).with_scalar("stamina_delta", v.clamp(-10.0, 10.0)),
        );
    }
    canonicalize_digests(&mut actual);
    canonicalize_digests(&mut expected);

    let receipt = synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(receipt.verified_zero_divergence);
    assert_eq!(receipt.after_divergences, 0);
    assert!(matches!(
        receipt.diagnosis.primary_class,
        Some(DivergenceClass::ClampSaturation {
            min_bound: Some(lo),
            max_bound: Some(hi),
            max_residual
        }) if (lo - (-10.0)).abs() < 1e-12 && (hi - 10.0).abs() < 1e-12 && max_residual == 0.0
    ));

    // One-sided upper clamp (max_bound = Some(100.0), min_bound = None).
    let mut act_hi = OracleTrace::new("sheet_5_actor_health", 120, 8);
    let mut exp_hi = OracleTrace::new("sheet_5_actor_health", 120, 8);
    for (idx, &v) in [25.0, 50.0, 80.0, 100.0, 120.0, 145.0].iter().enumerate() {
        act_hi.push_frame(OracleFrame::new(idx as u64, 0).with_scalar("health", v));
        exp_hi.push_frame(OracleFrame::new(idx as u64, 0).with_scalar("health", v.min(100.0)));
    }
    canonicalize_digests(&mut act_hi);
    canonicalize_digests(&mut exp_hi);

    let hi_receipt = synthesize_and_verify_repair(&exp_hi, &act_hi, BatchDiffTolerance::EXACT);
    assert!(hi_receipt.verified_zero_divergence);
    assert!(matches!(
        hi_receipt.diagnosis.primary_class,
        Some(DivergenceClass::ClampSaturation {
            min_bound: None,
            max_bound: Some(hi),
            ..
        }) if (hi - 100.0).abs() < 1e-12
    ));
}

#[test]
fn closed_loop_tick_shift_frame_lag_and_tick_header_offset() {
    // Case A: Nonlinear trace where actual has 2 extra lead-in frames (lag = +2).
    let mut expected = OracleTrace::new("sheet_10_narrative_orchestrator", 120, 99);
    for tick in 0..10_u64 {
        let t = tick as f64;
        let mut frame = OracleFrame::new(tick, 0)
            .with_scalar("tension", (t * 0.45).sin() + 0.1 * t * t)
            .with_counter("beat", tick as i64 * 2);
        if tick == 4 {
            frame = frame.with_event("beat_branch");
        }
        expected.push_frame(frame);
    }
    canonicalize_digests(&mut expected);

    let mut actual_with_leadin = OracleTrace::new("sheet_10_narrative_orchestrator", 120, 99);
    for lead in 0..2_u64 {
        actual_with_leadin.push_frame(
            OracleFrame::new(lead, 0)
                .with_scalar("tension", -99.0 - lead as f64)
                .with_counter("beat", -1),
        );
    }
    for (idx, frame) in expected.frames.iter().enumerate() {
        let mut f = frame.clone();
        f.tick = (idx + 2) as u64;
        actual_with_leadin.push_frame(f);
    }
    canonicalize_digests(&mut actual_with_leadin);

    let lag_receipt =
        synthesize_and_verify_repair(&expected, &actual_with_leadin, BatchDiffTolerance::EXACT);
    assert!(lag_receipt.verified_zero_divergence);
    assert_eq!(lag_receipt.after_divergences, 0);
    assert!(matches!(
        lag_receipt.diagnosis.primary_class,
        Some(DivergenceClass::TickShift { lag_frames: 2, .. })
    ));
    assert!(
        lag_receipt
            .patch
            .ops
            .iter()
            .any(|op| matches!(op, RepairOp::ShiftTraceTicks { lag_frames: 2 }))
    );

    // Case B: Pure tick-header offset (actual[i].tick = expected[i].tick + 3, identical payloads).
    let mut actual_tick_off = expected.clone();
    for frame in &mut actual_tick_off.frames {
        frame.tick += 3;
    }
    canonicalize_digests(&mut actual_tick_off);

    let header_receipt =
        synthesize_and_verify_repair(&expected, &actual_tick_off, BatchDiffTolerance::EXACT);
    assert!(header_receipt.verified_zero_divergence);
    assert_eq!(header_receipt.after_divergences, 0);
    assert!(matches!(
        header_receipt.diagnosis.primary_class,
        Some(DivergenceClass::TickShift { lag_frames: 3, .. })
    ));
}

#[test]
fn closed_loop_event_reorder_missing_extra_counter_tag_and_digest_only() {
    // 1. EventReorder
    let expected = make_canonical_base_trace("sheet_7_combat_system", 6);
    let mut ev_actual = expected.clone();
    ev_actual.frames[2].events = vec![
        "stamina_spent".to_string(),
        "attack_hit".to_string(),
        "damage_applied".to_string(),
    ];
    canonicalize_digests(&mut ev_actual);
    let ev_receipt = synthesize_and_verify_repair(&expected, &ev_actual, BatchDiffTolerance::EXACT);
    assert!(ev_receipt.verified_zero_divergence);
    assert!(matches!(
        ev_receipt.diagnosis.primary_class,
        Some(DivergenceClass::EventReorder { divergent_ticks: 1 })
    ));

    // 2. MissingKey (scalar + counter)
    let mut exp_missing = expected.clone();
    for f in &mut exp_missing.frames {
        f.scalars.insert("gravity_z".to_string(), -9.81);
        f.counters.insert("team_id".to_string(), 2);
    }
    canonicalize_digests(&mut exp_missing);
    let miss_receipt =
        synthesize_and_verify_repair(&exp_missing, &expected, BatchDiffTolerance::EXACT);
    assert!(miss_receipt.verified_zero_divergence);
    assert!(miss_receipt.diagnosis.channel_diagnoses.iter().any(|d| {
        matches!(
            &d.classification,
            DivergenceClass::MissingKey { key, channel: ChannelKind::Scalar } if key == "gravity_z"
        )
    }));

    // 3. ExtraKey
    let mut act_extra = expected.clone();
    for f in &mut act_extra.frames {
        f.scalars.insert("debug_scratch".to_string(), 777.0);
    }
    canonicalize_digests(&mut act_extra);
    let extra_receipt =
        synthesize_and_verify_repair(&expected, &act_extra, BatchDiffTolerance::EXACT);
    assert!(extra_receipt.verified_zero_divergence);
    assert!(matches!(
        extra_receipt.diagnosis.primary_class,
        Some(DivergenceClass::ExtraKey { ref key, channel: ChannelKind::Scalar })
            if key == "debug_scratch"
    ));

    // 4. CounterDelta (constant offset)
    let mut act_counter = expected.clone();
    for f in &mut act_counter.frames {
        let a = f.counters["ammo"];
        f.counters.insert("ammo".to_string(), a - 4);
    }
    canonicalize_digests(&mut act_counter);
    let cnt_receipt =
        synthesize_and_verify_repair(&expected, &act_counter, BatchDiffTolerance::EXACT);
    assert!(cnt_receipt.verified_zero_divergence);
    assert!(matches!(
        cnt_receipt.diagnosis.primary_class,
        Some(DivergenceClass::CounterDelta { ref key, constant_offset: Some(4) }) if key == "ammo"
    ));

    // 5. TagMismatch (global added + removed tag)
    let mut act_tags = expected.clone();
    for f in &mut act_tags.frames {
        f.tags.remove("grounded");
        f.tags.insert("debug_overlay".to_string());
    }
    canonicalize_digests(&mut act_tags);
    let tag_receipt = synthesize_and_verify_repair(&expected, &act_tags, BatchDiffTolerance::EXACT);
    assert!(tag_receipt.verified_zero_divergence);
    assert!(matches!(
        tag_receipt.diagnosis.primary_class,
        Some(DivergenceClass::TagMismatch { ref added, ref removed })
            if added.contains("debug_overlay") && removed.contains("grounded")
    ));

    // 6. DigestOnly (0-ULP payload match, only state_digest corrupted)
    let mut act_digest = expected.clone();
    act_digest.frames[1].state_digest ^= 0xDEAD_BEEF;
    act_digest.frames[4].state_digest ^= 0xCAFE_BABE;
    let dig_receipt =
        synthesize_and_verify_repair(&expected, &act_digest, BatchDiffTolerance::EXACT);
    assert!(dig_receipt.verified_zero_divergence);
    assert!(matches!(
        dig_receipt.diagnosis.primary_class,
        Some(DivergenceClass::DigestOnly {
            divergent_frames: 2
        })
    ));
}

#[test]
fn multi_fault_compound_repair_and_unclassified_falsification() {
    // Compound multi-fault trace: Scale + Offset + CounterDelta + EventReorder + stale digests!
    let mut actual = make_canonical_base_trace("sheet_9_attachment_system", 10);
    let mut expected = actual.clone();
    for f in &mut expected.frames {
        let px = f.scalars["pos_x"];
        let vz = f.scalars["vel_z"];
        let ammo = f.counters["ammo"];
        f.scalars.insert("pos_x".to_string(), px * 100.0);
        f.scalars.insert("vel_z".to_string(), vz + 5.0);
        f.counters.insert("ammo".to_string(), ammo + 3);
    }
    actual.frames[2].events = vec![
        "damage_applied".to_string(),
        "stamina_spent".to_string(),
        "attack_hit".to_string(),
    ];
    canonicalize_digests(&mut expected);
    canonicalize_digests(&mut actual);

    let compound = synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(compound.verified_zero_divergence);
    assert_eq!(compound.after_divergences, 0);
    assert_eq!(compound.after_trace_digest, expected.trace_digest());
    assert!(compound.patch.ops.len() >= 5);

    // Falsification: genuinely nonlinear non-affine divergence must classify as Unclassified
    // and MUST NOT falsely claim verified_zero_divergence.
    let mut nl_expected = OracleTrace::new("sheet_7_combat_system", 120, 5);
    let mut nl_actual = OracleTrace::new("sheet_7_combat_system", 120, 5);
    for tick in 0..10_u64 {
        let x = (tick as f64) + 1.0;
        nl_actual.push_frame(OracleFrame::new(tick, 0).with_scalar("curve", x));
        nl_expected.push_frame(
            OracleFrame::new(tick, 0).with_scalar("curve", x * x * 0.35 + (x * 1.7).sin() * 4.0),
        );
    }
    canonicalize_digests(&mut nl_expected);
    canonicalize_digests(&mut nl_actual);

    let nl_receipt =
        synthesize_and_verify_repair(&nl_expected, &nl_actual, BatchDiffTolerance::EXACT);
    assert!(!nl_receipt.verified_zero_divergence);
    assert!(matches!(
        nl_receipt.diagnosis.primary_class,
        Some(DivergenceClass::Unclassified { max_abs_delta }) if max_abs_delta > 1.0
    ));
}

// =============================================================================
// 2. Parameter-Space Closed-Loop Auto-Tuner (Levenberg-Marquardt Recovery)
// =============================================================================

struct BallisticCombatHarness;

impl RepairableTraceHarness for BallisticCombatHarness {
    fn sheet_id(&self) -> &str {
        "sheet_7_combat_system"
    }

    fn run_with_params(&self, params: &BTreeMap<String, f64>) -> OracleTrace {
        let gravity = params.get("gravity").copied().unwrap_or(9.81);
        let drag = params.get("drag_damping").copied().unwrap_or(0.15);
        let muzzle = params.get("muzzle_speed").copied().unwrap_or(45.0);
        let dmg_scale = params.get("damage_scale").copied().unwrap_or(1.25);

        let dt = 1.0_f64 / 120.0_f64;
        let mut pos_x = 0.0_f64;
        let mut pos_z = 1.6_f64;
        let mut vel_x = muzzle * 0.866_025_4;
        let mut vel_z = muzzle * 0.5;

        let mut trace = OracleTrace::new(self.sheet_id(), 120, 777);
        for tick in 0..30_u64 {
            let decay = (-drag * dt).exp();
            vel_x *= decay;
            vel_z = (vel_z - gravity * dt) * decay;
            pos_x += vel_x * dt;
            pos_z += vel_z * dt;
            let speed = (vel_x * vel_x + vel_z * vel_z).sqrt();
            let impact_dmg = dmg_scale * speed;

            let mut frame = OracleFrame::new(tick, 0)
                .with_scalar("pos_x", pos_x)
                .with_scalar("pos_z", pos_z)
                .with_scalar("vel_z", vel_z)
                .with_scalar("impact_dmg", impact_dmg);
            frame.state_digest = compute_canonical_frame_digest(&frame);
            trace.push_frame(frame);
        }
        trace
    }
}

#[test]
fn parameter_space_auto_tuner_recovers_perturbed_physics_combat_params() {
    let harness = BallisticCombatHarness;
    let mut true_params = BTreeMap::new();
    true_params.insert("gravity".to_string(), 9.81);
    true_params.insert("drag_damping".to_string(), 0.15);
    true_params.insert("muzzle_speed".to_string(), 45.0);
    true_params.insert("damage_scale".to_string(), 1.25);

    let expected = harness.run_with_params(&true_params);

    let mut wrong_params = BTreeMap::new();
    wrong_params.insert("gravity".to_string(), 13.4);
    wrong_params.insert("drag_damping".to_string(), 0.45);
    wrong_params.insert("muzzle_speed".to_string(), 31.0);
    wrong_params.insert("damage_scale".to_string(), 0.78);

    let mut bounds = BTreeMap::new();
    bounds.insert("gravity".to_string(), (0.5, 40.0));
    bounds.insert("drag_damping".to_string(), (0.0, 5.0));
    bounds.insert("muzzle_speed".to_string(), (5.0, 200.0));
    bounds.insert("damage_scale".to_string(), (0.1, 10.0));

    let config = ParamAutoRepairConfig {
        max_iterations: 48,
        fd_step: 1e-6,
        target_max_scalar_delta: 1e-9,
        param_bounds: bounds,
        verify_tolerance: BatchDiffTolerance::new(1e-6, 0.0),
    };

    let receipt_a = auto_repair_harness_params(&harness, &expected, &wrong_params, &config);
    let receipt_b = auto_repair_harness_params(&harness, &expected, &wrong_params, &config);

    assert_eq!(
        receipt_a, receipt_b,
        "auto-tuner must be 100% deterministic"
    );
    assert_eq!(receipt_a.receipt_digest, receipt_a.compute_receipt_digest());
    assert!(receipt_a.converged);
    assert!(receipt_a.verified_zero_divergence);
    assert!(receipt_a.before_max_scalar_delta > 10.0);
    assert!(receipt_a.after_max_scalar_delta < 1e-6);

    for (key, &truth) in &true_params {
        let got = receipt_a.repaired_params[key];
        assert!(
            (got - truth).abs() < 1e-5,
            "parameter '{key}' mismatch: expected={truth} recovered={got}"
        );
    }
}

// =============================================================================
// 3. Complete 93-Row Parity Registry vs Live `parity.json` (Strictly Read-Only)
// =============================================================================

#[test]
fn hyper_93_registry_matches_live_parity_json_exact_93_of_93_and_readonly() {
    assert_eq!(HYPER_93_PARITY_REGISTRY.len(), HYPER_93_ROW_COUNT);
    assert_eq!(HYPER_93_ROW_COUNT, 93);

    // Verify contiguous IDs 1..=93, exact #54 typo preservation, and every canonical sheet resolves.
    let mut seen_ids = BTreeSet::new();
    for (idx, spec) in HYPER_93_PARITY_REGISTRY.iter().enumerate() {
        assert_eq!(spec.id, (idx + 1) as u32);
        assert!(seen_ids.insert(spec.id));
        assert!(!spec.name.is_empty());
        assert!(!spec.owning_crate.is_empty());
        assert!(!spec.owning_module.is_empty());
        let resolved = resolve_sheet_to_row_ids(spec.canonical_sheet_id);
        assert!(
            resolved.contains(&spec.id),
            "canonical sheet '{}' did not resolve to row {}",
            spec.canonical_sheet_id,
            spec.id
        );
    }
    assert_eq!(lookup_row_spec(54).unwrap().name, "PowerManagment");
    assert_eq!(
        resolve_sheet_to_row_ids("sheet_54_power_management"),
        vec![54]
    );
    assert_eq!(resolve_sheet_to_row_ids("sheet_6_hyper_fps"), vec![3]);
    assert_eq!(resolve_sheet_to_row_ids("sheet_7_combat_system"), vec![13]);
    assert_eq!(resolve_sheet_to_row_ids("sheet_8_defense_system"), vec![14]);
    assert_eq!(
        resolve_sheet_to_row_ids("sheet_9_attachment_system"),
        vec![16]
    );
    assert_eq!(
        resolve_sheet_to_row_ids("sheet_10_narrative_orchestrator"),
        vec![30]
    );
    assert_eq!(resolve_sheet_to_row_ids("sheet_fps_locomotion"), vec![1]);
    assert_eq!(
        resolve_sheet_to_row_ids("sheet_4_hyper_abilities"),
        vec![8, 9, 81]
    );
    assert_eq!(
        resolve_sheet_to_row_ids("sheet_w3_s2_hyper_rpg_oracle"),
        vec![7, 11, 15, 17, 19, 20, 21, 22, 23, 25, 26, 65]
    );
    assert!(resolve_sheet_to_row_ids("sheet_outside_escape").is_empty());

    let parity_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/ports/hyper-gamedev-suite/parity.json");
    if !parity_path.exists() {
        return;
    }

    let before_bytes = fs::read(&parity_path).expect("read parity.json before");
    let before_hash = fnv1a_bytes(&before_bytes);

    // Standalone read-only 93-row audit matrix (no report).
    let standalone =
        build_parity_93_audit_matrix(&parity_path, None).expect("build standalone 93-row matrix");
    assert_eq!(standalone.total, 93);
    assert_eq!(standalone.rows.len(), 93);
    assert_eq!(standalone.passed, 0);
    assert_eq!(standalone.diverged, 0);
    assert_eq!(standalone.missing_actual, 0);
    assert_eq!(standalone.covered_by_harness, 0);
    assert_eq!(standalone.schema_only, 13);
    assert_eq!(standalone.pending, 80);
    assert_eq!(standalone.matrix_digest, standalone.compute_matrix_digest());
    let standalone_json = standalone
        .to_canonical_json()
        .expect("canonical matrix json");
    let decoded: Hyper93AuditMatrix =
        serde_json::from_str(&standalone_json).expect("roundtrip matrix json");
    assert_eq!(standalone, decoded);

    // Report-backed 93-row audit matrix exercising 1:1 + composite legacy aliases.
    let mut expected = BTreeMap::new();
    let mut actual = BTreeMap::new();
    for sheet_id in [
        "sheet_4_hyper_abilities",
        "sheet_w3_s2_hyper_rpg_oracle",
        "sheet_fps_locomotion",
        "sheet_6_hyper_fps",
    ] {
        let trace = make_canonical_base_trace(sheet_id, 4);
        expected.insert(format!("{sheet_id}.json"), Ok(trace.clone()));
        actual.insert(format!("{sheet_id}.json"), Ok(trace));
    }
    // One diverged sheet (CombatSystem) and one missing actual (DefenseSystem).
    let combat_exp = make_canonical_base_trace("sheet_7_combat_system", 4);
    let mut combat_act = combat_exp.clone();
    combat_act.frames[0]
        .scalars
        .insert("pos_x".to_string(), 999.0);
    expected.insert("sheet_7_combat_system.json".to_string(), Ok(combat_exp));
    actual.insert("sheet_7_combat_system.json".to_string(), Ok(combat_act));

    let def_exp = make_canonical_base_trace("sheet_8_defense_system", 4);
    expected.insert("sheet_8_defense_system.json".to_string(), Ok(def_exp));

    let report = compare_trace_maps(&expected, &actual, BatchDiffTolerance::EXACT);
    let matrix = build_parity_93_audit_matrix(&parity_path, Some(&report))
        .expect("build report-backed 93-row matrix");

    assert_eq!(matrix.total, 93);
    // Passed: [1, 3] + [8, 9, 81] + [7, 11, 15, 17, 19, 20, 21, 22, 23, 25, 26, 65] = 17 distinct rows.
    assert_eq!(matrix.passed, 17);
    assert_eq!(matrix.diverged, 1);
    assert_eq!(matrix.missing_actual, 1);
    assert_eq!(matrix.covered_by_harness, 19);
    assert!(matrix.unmapped_report_sheets.is_empty());
    assert_eq!(matrix.rows[12].audit_status, RowAuditStatus::Diverged);
    assert_eq!(matrix.rows[13].audit_status, RowAuditStatus::MissingActual);

    // Also verify `summarize_parity_coverage_readonly` resolves legacy/composite aliases cleanly.
    let coverage = summarize_parity_coverage_readonly(&parity_path, &report)
        .expect("coverage with composite aliases");
    assert_eq!(coverage.total_rows, 93);
    assert_eq!(coverage.matched_passed, 17);
    assert!(coverage.unmatched_passed_candidates.is_empty());

    // Read-only proof: parity.json bytes & FNV-1a digest unchanged.
    let after_bytes = fs::read(&parity_path).expect("read parity.json after");
    assert_eq!(before_bytes.len(), after_bytes.len());
    assert_eq!(before_hash, fnv1a_bytes(&after_bytes));
}

// =============================================================================
// 4. `hyper_oracle_diff` CLI End-to-End (`--diagnose`, `--verify-repair`,
//    `--parity-matrix`, and `--out parity.json` refusal)
// =============================================================================

#[test]
fn cli_diagnose_verify_repair_parity_matrix_and_protected_out_refusal() {
    let bin = env!("CARGO_BIN_EXE_hyper_oracle_diff");
    let tmp = TempDirGuard::new("cli_repair");
    let exp_dir = tmp.path().join("expected");
    let act_dir = tmp.path().join("actual");
    fs::create_dir_all(&exp_dir).unwrap();
    fs::create_dir_all(&act_dir).unwrap();

    // Trace 1: cm <-> m ScaleMismatch (factor = 100.0).
    let mut fps_act = make_canonical_base_trace("sheet_6_hyper_fps", 6);
    let mut fps_exp = fps_act.clone();
    for f in &mut fps_exp.frames {
        let x = f.scalars["pos_x"];
        f.scalars.insert("pos_x".to_string(), x * 100.0);
    }
    canonicalize_digests(&mut fps_exp);
    canonicalize_digests(&mut fps_act);
    write_trace(&exp_dir, "sheet_6_hyper_fps.json", &fps_exp);
    write_trace(&act_dir, "sheet_6_hyper_fps.json", &fps_act);

    // Trace 2: EventReorder.
    let combat_exp = make_canonical_base_trace("sheet_7_combat_system", 6);
    let mut combat_act = combat_exp.clone();
    combat_act.frames[2].events = vec![
        "stamina_spent".to_string(),
        "damage_applied".to_string(),
        "attack_hit".to_string(),
    ];
    canonicalize_digests(&mut combat_act);
    write_trace(&exp_dir, "sheet_7_combat_system.json", &combat_exp);
    write_trace(&act_dir, "sheet_7_combat_system.json", &combat_act);

    // 1. `--diagnose --verify-repair --json` -> MUST STILL exit 1 (CI honesty!),
    //    and report 2/2 verified closed-loop repairs in JSON!
    let out_repair = Command::new(bin)
        .args([
            "--expected",
            exp_dir.to_str().unwrap(),
            "--actual",
            act_dir.to_str().unwrap(),
            "--diagnose",
            "--verify-repair",
            "--json",
        ])
        .output()
        .expect("spawn hyper_oracle_diff --diagnose --verify-repair --json");
    assert_eq!(
        out_repair.status.code(),
        Some(1),
        "raw diverged diff must exit 1 even under --verify-repair, stderr={}",
        String::from_utf8_lossy(&out_repair.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&out_repair.stdout).expect("parse extended JSON");
    assert_eq!(parsed["diverged_total"].as_u64(), Some(2));
    assert_eq!(parsed["repaired_verified"].as_u64(), Some(2));
    assert_eq!(parsed["diagnostics"].as_array().map(Vec::len), Some(2));
    assert_eq!(parsed["repair_receipts"].as_array().map(Vec::len), Some(2));

    // 2. Human-readable `--verify-repair` prints `repaired_verified: 2/2` and exits 1.
    let out_text = Command::new(bin)
        .args([
            "--expected",
            exp_dir.to_str().unwrap(),
            "--actual",
            act_dir.to_str().unwrap(),
            "--verify-repair",
        ])
        .output()
        .expect("spawn hyper_oracle_diff --verify-repair text");
    assert_eq!(out_text.status.code(), Some(1));
    let text_stdout = String::from_utf8_lossy(&out_text.stdout);
    assert!(
        text_stdout.contains("repaired_verified: 2/2"),
        "expected 'repaired_verified: 2/2' in stdout, got:\n{text_stdout}"
    );

    // 3. Protected `--out parity.json` refusal -> exit 2 and file untouched.
    let mock_parity = tmp.path().join("parity.json");
    let mock_bytes = b"{\"protected\":true}\n";
    fs::write(&mock_parity, mock_bytes).unwrap();
    let out_refuse = Command::new(bin)
        .args([
            "--expected",
            exp_dir.to_str().unwrap(),
            "--actual",
            act_dir.to_str().unwrap(),
            "--verify-repair",
            "--out",
            mock_parity.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff --out parity.json");
    assert_eq!(out_refuse.status.code(), Some(2));
    assert_eq!(fs::read(&mock_parity).unwrap(), mock_bytes);

    // 4. Standalone `--parity-json <real parity.json> --parity-matrix` -> exit 0!
    let real_parity = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/ports/hyper-gamedev-suite/parity.json");
    if real_parity.exists() {
        let out_matrix = Command::new(bin)
            .args([
                "--parity-json",
                real_parity.to_str().unwrap(),
                "--parity-matrix",
            ])
            .output()
            .expect("spawn hyper_oracle_diff standalone --parity-matrix");
        assert_eq!(
            out_matrix.status.code(),
            Some(0),
            "standalone --parity-matrix should exit 0, stderr={}",
            String::from_utf8_lossy(&out_matrix.stderr)
        );
        let matrix: Hyper93AuditMatrix =
            serde_json::from_slice(&out_matrix.stdout).expect("parse standalone matrix JSON");
        assert_eq!(matrix.total, 93);
        assert_eq!(matrix.schema_only, 13);

        // Standalone `--parity-matrix` also refuses `--out parity.json`!
        let out_matrix_refuse = Command::new(bin)
            .args([
                "--parity-json",
                real_parity.to_str().unwrap(),
                "--parity-matrix",
                "--out",
                mock_parity.to_str().unwrap(),
            ])
            .output()
            .expect("spawn standalone matrix refuse --out parity.json");
        assert_eq!(out_matrix_refuse.status.code(), Some(2));
        assert_eq!(fs::read(&mock_parity).unwrap(), mock_bytes);
    }
}

// =============================================================================
// 5. Closed-Loop Diagnosis + Repair Throughput Micro-Benchmark (`black_box`)
// =============================================================================

#[test]
fn bench_closed_loop_diagnose_and_repair_throughput() {
    let mut actual = make_canonical_base_trace("sheet_6_hyper_fps", 32);
    let mut expected = actual.clone();
    for f in &mut expected.frames {
        let px = f.scalars["pos_x"];
        let vz = f.scalars["vel_z"];
        let ammo = f.counters["ammo"];
        f.scalars.insert("pos_x".to_string(), px * 100.0);
        f.scalars.insert("vel_z".to_string(), vz + 3.5);
        f.counters.insert("ammo".to_string(), ammo + 2);
    }
    actual.frames[2].events = vec![
        "stamina_spent".to_string(),
        "attack_hit".to_string(),
        "damage_applied".to_string(),
    ];
    canonicalize_digests(&mut expected);
    canonicalize_digests(&mut actual);

    // Quick sanity check on series extraction & diagnosis before timing loop.
    let series = extract_divergence_series(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(series.total_divergences > 0);
    let diag = diagnose_trace_divergence(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(diag.primary_class.is_some());

    const ITERS: usize = 200;
    let start = Instant::now();
    let mut digest_acc = 0_u64;
    for _ in 0..ITERS {
        let receipt = synthesize_and_verify_repair(
            black_box(&expected),
            black_box(&actual),
            BatchDiffTolerance::EXACT,
        );
        assert!(receipt.verified_zero_divergence);
        digest_acc ^= black_box(receipt.receipt_digest);
    }
    let elapsed_secs = start.elapsed().as_secs_f64().max(1e-9);
    let ops_per_sec = (ITERS as f64) / elapsed_secs;
    let us_per_op = (elapsed_secs * 1e6) / (ITERS as f64);
    println!(
        "Closed-Loop Diagnose+Repair (32-frame 4-fault) | {ITERS} iters | {ops_per_sec:.0} repairs/s | {us_per_op:.1} us/repair"
    );
    assert!(ops_per_sec.is_finite() && ops_per_sec > 0.0);
    // Prevent dead-code elimination of accumulator while verifying even-iteration XOR cancellation.
    assert_eq!(black_box(digest_acc), 0);
}

#[test]
fn all_wave1_through_wave4_emitted_sheet_ids_resolve_in_93_registry() {
    let emitted = [
        // Wave 2
        "sheet_6_hyper_fps",
        "sheet_7_combat_system",
        "sheet_8_defense_system",
        "sheet_9_attachment_system",
        "sheet_10_narrative_orchestrator",
        // Wave 3
        "sheet_4_hyper_abilities",
        "sheet_w3_s2_hyper_rpg_oracle",
        // Wave 4 S1 (foreplay-sim)
        "sheet_13_lock_system",
        "sheet_14_time_weather_regions",
        "sheet_15_progression_abilities",
        "sheet_16_world_interaction",
        "sheet_17_npc_society",
        "sheet_18_exploration_media",
        "sheet_19_multiplayer_ops",
        // Wave 4 S2 (foreplay-ai)
        "sheet_ai_utility_blackboard",
        "sheet_ai_perception_memory",
        "sheet_ai_companion_system",
        "sheet_ai_statetree_smartobjects",
        "sheet_ai_living_routines",
        "sheet_ai_encounter_director",
        "sheet_ai_goap_htn",
        // Wave 4 S3 (foreplay-fps)
        "sheet_fps_locomotion",
        "sheet_fps_first_person_scene",
        "sheet_fps_parkour",
        "sheet_fps_wingsuit_aerial",
        "sheet_fps_weapon_rig",
        "sheet_fps_heroic_combat",
        "sheet_fps_attachments",
    ];
    for sheet in emitted {
        let rows = resolve_sheet_to_row_ids(sheet);
        assert!(
            !rows.is_empty(),
            "emitted sheet_id '{sheet}' failed to resolve in HYPER_93_PARITY_REGISTRY"
        );
    }
    // Verify sheet_13_lock_system covers both Row 40 (LockSystem) and Row 41 (LockpickSystem).
    let lock_rows = resolve_sheet_to_row_ids("sheet_13_lock_system");
    assert!(
        lock_rows.contains(&40) && lock_rows.contains(&41),
        "got {lock_rows:?}"
    );
}

#[test]
fn multi_alias_same_row_candidates_are_both_consumed_in_parity_summary() {
    let mut expected: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
    let mut actual: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
    let t1 = make_canonical_base_trace("sheet_9_attachment_system", 4);
    let t2 = make_canonical_base_trace("sheet_fps_attachments", 4);
    expected.insert("sheet_9_attachment_system".to_string(), Ok(t1.clone()));
    actual.insert("sheet_9_attachment_system".to_string(), Ok(t1));
    expected.insert("sheet_fps_attachments".to_string(), Ok(t2.clone()));
    actual.insert("sheet_fps_attachments".to_string(), Ok(t2));

    let report = compare_trace_maps(&expected, &actual, BatchDiffTolerance::EXACT);
    let parity_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/ports/hyper-gamedev-suite/parity.json");
    let summary = foreplay_porthost::hyper_batch_oracle::summarize_parity_coverage_readonly(
        &parity_path,
        &report,
    )
    .expect("summarize_parity_coverage_readonly");
    assert!(
        summary.unmatched_passed_candidates.is_empty(),
        "both aliases for AttachmentSystem must be consumed; unmatched={:?}",
        summary.unmatched_passed_candidates
    );
}

#[test]
fn adversarial_repair_guards_frame_truncation_i64_min_and_sum_xx_inf() {
    // AUD-2: Harness that truncates frames on perturbed params must not panic OOB or falsely converge.
    struct TruncatingHarness;
    impl RepairableTraceHarness for TruncatingHarness {
        fn sheet_id(&self) -> &str {
            "sheet_trunc_test"
        }
        fn run_with_params(&self, params: &BTreeMap<String, f64>) -> OracleTrace {
            let k = params.get("k").copied().unwrap_or(1.0);
            let n = if (k - 1.0).abs() > 0.25 { 2 } else { 6 };
            let mut trace = OracleTrace::new("sheet_trunc_test", 120, 7);
            for i in 0..n {
                let mut f = OracleFrame::new(i as u64, 0).with_scalar("x", k * (i as f64 + 1.0));
                f.state_digest = compute_canonical_frame_digest(&f);
                trace.push_frame(f);
            }
            trace
        }
    }
    let expected = TruncatingHarness.run_with_params(&BTreeMap::from([("k".to_string(), 1.15)]));
    let receipt = auto_repair_harness_params(
        &TruncatingHarness,
        &expected,
        &BTreeMap::from([("k".to_string(), 1.05)]),
        &ParamAutoRepairConfig::default(),
    );
    assert!(receipt.verified_zero_divergence);

    // AUD-5a: Tick header offset == 1<<63 (would wrap to i64::MIN in `as i64`) must not panic.
    let mut exp = make_canonical_base_trace("sheet_i64_min", 4);
    let mut act = exp.clone();
    for (i, f) in exp.frames.iter_mut().enumerate() {
        f.tick = i as u64;
    }
    for (i, f) in act.frames.iter_mut().enumerate() {
        f.tick = (1_u64 << 63) + (i as u64);
    }
    let _ = synthesize_and_verify_repair(&exp, &act, BatchDiffTolerance::EXACT);

    // AUD-5b: Extreme actual scalar (1e200 -> sum_xx = +inf) must not misclassify as scale 0.0.
    let mut exp_big = OracleTrace::new("sheet_big_xx", 120, 1);
    let mut act_big = OracleTrace::new("sheet_big_xx", 120, 1);
    for (i, ev) in [1.0_f64, 5.0, 9.0].into_iter().enumerate() {
        let mut ef = OracleFrame::new(i as u64, 0).with_scalar("v", ev);
        ef.state_digest = compute_canonical_frame_digest(&ef);
        exp_big.push_frame(ef);
        let mut af = OracleFrame::new(i as u64, 0).with_scalar("v", 1e200);
        af.state_digest = compute_canonical_frame_digest(&af);
        act_big.push_frame(af);
    }
    let diag = diagnose_trace_divergence(&exp_big, &act_big, BatchDiffTolerance::EXACT);
    for d in &diag.channel_diagnoses {
        assert!(
            !matches!(d.classification, DivergenceClass::ScaleMismatch { .. }),
            "sum_xx=+inf must not produce false ScaleMismatch: {:?}",
            d.classification
        );
    }

    // AUD-5c: Manual ShiftTraceTicks with extreme i64::MIN / i64::MAX must not panic.
    let base = make_canonical_base_trace("sheet_extreme_lag", 4);
    for extreme_lag in [i64::MIN, i64::MAX] {
        let patch = RepairPatch {
            schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
            sheet_id: "sheet_extreme_lag".to_string(),
            ops: vec![RepairOp::ShiftTraceTicks {
                lag_frames: extreme_lag,
            }],
        };
        let repaired = apply_trace_repair(&base, &patch);
        assert_eq!(repaired.frames.len(), base.frames.len());
    }
}

#[test]
fn event_reorder_preserves_non_lexicographic_reference_order_and_matching_frames() {
    let mut expected = make_canonical_base_trace("sheet_7_combat_system", 4);
    // Frame 0: non-sorted and already matching in actual (must stay untouched).
    expected.frames[0].events = vec!["b".to_string(), "a".to_string()];
    // Frame 1: non-sorted and reversed in actual (["z", "a"] vs ["a", "z"]).
    expected.frames[1].events = vec!["z".to_string(), "a".to_string()];
    // Frame 2: non-sorted with duplicate event names.
    expected.frames[2].events = vec!["a".to_string(), "z".to_string(), "a".to_string()];

    let mut actual = expected.clone();
    actual.frames[1].events = vec!["a".to_string(), "z".to_string()];
    actual.frames[2].events = vec!["z".to_string(), "a".to_string(), "a".to_string()];
    canonicalize_digests(&mut expected);
    canonicalize_digests(&mut actual);

    let receipt = synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
    assert!(
        receipt.verified_zero_divergence,
        "expected zero divergence after permutation repair, got {:?}",
        receipt
    );
    assert_eq!(receipt.after_trace_digest, expected.trace_digest());
    assert!(
        !receipt
            .patch
            .ops
            .iter()
            .any(|op| matches!(op, RepairOp::CanonicalSortEvents)),
        "must not emit CanonicalSortEvents when reference frames are not sorted"
    );
    assert!(receipt.patch.ops.iter().any(|op| matches!(
        op,
        RepairOp::ReorderEvents { frame_permutations }
            if frame_permutations.len() == 2
                && frame_permutations[0].frame_index == 1
                && frame_permutations[0].indices == vec![1, 0]
                && frame_permutations[1].frame_index == 2
                && frame_permutations[1].indices == vec![1, 0, 2]
    )));

    let repaired = apply_trace_repair(&actual, &receipt.patch);
    assert_eq!(repaired.frames[0].events, vec!["b", "a"]);
    assert_eq!(repaired.frames[1].events, vec!["z", "a"]);
    assert_eq!(repaired.frames[2].events, vec!["a", "z", "a"]);
}
