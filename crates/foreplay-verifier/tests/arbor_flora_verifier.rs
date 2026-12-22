// SPDX-License-Identifier: GPL-3.0-only
//! Wave 29 Arbor & Flora Integration Verifier
//! (`crates/foreplay-verifier/tests/arbor_flora_verifier.rs`).

#![forbid(unsafe_code)]

use foreplay_verifier::wave29_arbor_flora_suites::{
    audit_wave29_mpl_gpl_lgpl_license_boundary, run_wave29_arbor_flora_suites,
    verify_wave29_arbor_biological_topological_invariants_suite,
    verify_wave29_arbor_ecosystem_physics_audio_lease_suite,
    verify_wave29_arbor_hardware_vram_zero_stall_budget_suite,
    verify_wave29_arbor_visual_flip_and_license_gate_suite,
};

#[test]
fn wave29_suite1_biological_and_topological_invariants_hold() {
    let receipt = verify_wave29_arbor_biological_topological_invariants_suite();
    assert!(receipt.cases_executed > 0);
    assert!(
        receipt.invariants_held,
        "Suite '{}' failed",
        receipt.suite_name
    );
}

#[test]
fn wave29_suite2_hardware_vram_and_zero_stall_budgets_hold() {
    let receipt = verify_wave29_arbor_hardware_vram_zero_stall_budget_suite();
    assert!(receipt.cases_executed > 0);
    assert!(
        receipt.invariants_held,
        "Suite '{}' failed",
        receipt.suite_name
    );
}

#[test]
fn wave29_suite3_ecosystem_physics_audio_and_lease_gates_hold() {
    let receipt = verify_wave29_arbor_ecosystem_physics_audio_lease_suite();
    assert!(receipt.cases_executed > 0);
    assert!(
        receipt.invariants_held,
        "Suite '{}' failed",
        receipt.suite_name
    );
}

#[test]
fn wave29_suite4_visual_flip_and_license_boundary_gates_hold() {
    let receipt = verify_wave29_arbor_visual_flip_and_license_gate_suite();
    assert!(receipt.cases_executed > 0);
    assert!(
        receipt.invariants_held,
        "Suite '{}' failed",
        receipt.suite_name
    );
}

#[test]
fn wave29_all_arbor_flora_suites_and_license_audit_pass() {
    let scanned = audit_wave29_mpl_gpl_lgpl_license_boundary()
        .expect("workspace MPL-2.0 vs GPL-3.0-only / LGPL audit");
    assert!(scanned >= 28);

    let receipts = run_wave29_arbor_flora_suites();
    assert_eq!(receipts.len(), 4);
    for r in receipts {
        assert!(r.cases_executed > 0, "{} executed 0 cases", r.suite_name);
        assert!(r.invariants_held, "{} failed invariants", r.suite_name);
    }
}
