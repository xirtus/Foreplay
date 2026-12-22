// SPDX-License-Identifier: GPL-3.0-only
//! Wave 2 Godot-Plus Cross-Crate Integration & Adversarial `proptest` Fuzzing Gate
//! (`crates/foreplay-verifier/tests/godot_plus_integration.rs`).

use foreplay_verifier::godot_plus_suites::{
    check_cyclic_dependency_graph_rejection, check_degenerate_triangles_resilience,
    check_nan_inf_velocities_resilience, check_overlapping_fog_and_decals_stress,
    check_pck_bitflip_tamper_fuzz, check_random_gdshader_fuzz,
    check_tween_and_curve3d_monotonicity, run_all_godot_plus_suites,
    verify_godot_plus_csg_nav_crowd_rapier_pipeline,
    verify_godot_plus_multiplayer_audio_xr_pipeline,
    verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline,
    verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline,
};
use proptest::prelude::*;

#[test]
fn integration_csg_navmesh_crowd_rapier_character_ragdoll_softbody() {
    let receipt = verify_godot_plus_csg_nav_crowd_rapier_pipeline();
    assert!(
        receipt.invariants_held,
        "{} failed invariants",
        receipt.suite_name
    );
    assert!(receipt.cases_executed >= 6);
}

#[test]
fn integration_noise_curve_lightmap_gdshader_all_domains_hdr_csm() {
    let receipt = verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline();
    assert!(
        receipt.invariants_held,
        "{} failed invariants",
        receipt.suite_name
    );
    assert!(receipt.cases_executed >= 8);
}

#[test]
fn integration_resource_dag_mod_vfs_pck_v3_and_config_file() {
    let receipt = verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline();
    assert!(
        receipt.invariants_held,
        "{} failed invariants",
        receipt.suite_name
    );
    assert!(receipt.cases_executed >= 3);
}

#[test]
fn integration_scene_multiplayer_audio_15_effects_reverb_interactive_xr() {
    let receipt = verify_godot_plus_multiplayer_audio_xr_pipeline();
    assert!(
        receipt.invariants_held,
        "{} failed invariants",
        receipt.suite_name
    );
    assert!(receipt.cases_executed >= 3);
}

#[test]
fn integration_all_godot_plus_suites_and_corpus_pass() {
    let receipts = run_all_godot_plus_suites();
    assert!(receipts.len() >= 11);
    for r in &receipts {
        assert!(
            r.invariants_held,
            "Suite '{}' failed invariants",
            r.suite_name
        );
        assert!(
            r.cases_executed > 0,
            "Suite '{}' executed 0 cases",
            r.suite_name
        );
    }
}

fn arb_degenerate_scalar() -> impl Strategy<Value = f32> {
    prop_oneof![
        4 => -10.0f32..10.0,
        2 => Just(0.0f32),
        1 => Just(1e-9f32),
        1 => Just(-1e-9f32),
        1 => Just(1e6f32),
        1 => Just(f32::NAN),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NEG_INFINITY),
    ]
}

fn arb_degenerate_tri() -> impl Strategy<Value = [[f32; 3]; 3]> {
    prop_oneof![
        // Zero-area or collinear triangle
        (
            [
                arb_degenerate_scalar(),
                arb_degenerate_scalar(),
                arb_degenerate_scalar()
            ],
            [
                arb_degenerate_scalar(),
                arb_degenerate_scalar(),
                arb_degenerate_scalar()
            ],
        )
            .prop_map(|(a, b)| {
                let mid = [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                ];
                [a, b, mid]
            }),
        // Arbitrary triple
        [
            [
                arb_degenerate_scalar(),
                arb_degenerate_scalar(),
                arb_degenerate_scalar()
            ],
            [
                arb_degenerate_scalar(),
                arb_degenerate_scalar(),
                arb_degenerate_scalar()
            ],
            [
                arb_degenerate_scalar(),
                arb_degenerate_scalar(),
                arb_degenerate_scalar()
            ],
        ],
    ]
}

fn arb_adversarial_float() -> impl Strategy<Value = f32> {
    prop_oneof![
        3 => -100.0f32..100.0,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(f32::MIN_POSITIVE),
        1 => Just(1e-40f32),
        1 => Just(1e12f32),
        2 => Just(f32::NAN),
        2 => Just(f32::INFINITY),
        2 => Just(f32::NEG_INFINITY),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn proptest_degenerate_triangles_resilience(
        tris in prop::collection::vec(arb_degenerate_tri(), 1..=6)
    ) {
        let res = check_degenerate_triangles_resilience(&tris);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_nan_inf_velocities_resilience(
        vx in arb_adversarial_float(),
        vy in arb_adversarial_float(),
        vz in arb_adversarial_float(),
        dt in arb_adversarial_float(),
    ) {
        let res = check_nan_inf_velocities_resilience([vx, vy, vz], dt);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_overlapping_fog_volumes_and_decals_stress(
        vols in prop::collection::vec(
            (
                any::<u8>(),
                [-10.0f32..10.0, -5.0f32..5.0, -10.0f32..10.0],
                [0.2f32..6.0, 0.2f32..6.0, 0.2f32..6.0],
                -1.0f32..2.5,
                -0.95f32..0.95,
            ),
            1..=8
        ),
        decs in prop::collection::vec(
            (
                [-5.0f32..5.0, -5.0f32..5.0, -5.0f32..5.0],
                [0.2f32..5.0, 0.2f32..5.0, 0.2f32..5.0],
                [0.0f32..1.0, 0.0f32..1.0, 0.0f32..1.0, 0.0f32..1.0],
                0.0f32..1.0,
            ),
            1..=10
        )
    ) {
        let res = check_overlapping_fog_and_decals_stress(&vols, &decs);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_random_gdshader_fuzz_inputs(
        domain in any::<u8>(),
        body in "[a-zA-Z0-9_ \n\t;(){}=+/*.,:#<>\\[\\]\\-\"]{0,160}"
    ) {
        let res = check_random_gdshader_fuzz(domain, &body);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_pck_bitflip_tamper_fuzz(
        v3 in any::<bool>(),
        payload in prop::collection::vec(any::<u8>(), 1..=256),
        flip_offset in any::<usize>(),
        flip_bit in 0u8..8,
    ) {
        let res = check_pck_bitflip_tamper_fuzz(v3, &payload, flip_offset, flip_bit);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_cyclic_dependency_graph_rejection(
        node_count in 2usize..=7,
        extra_edges in prop::collection::vec((0usize..7, 0usize..7), 0..=8)
    ) {
        let res = check_cyclic_dependency_graph_rejection(node_count, &extra_edges);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }

    #[test]
    fn proptest_tween_and_curve3d_monotonicity(
        step_dts in prop::collection::vec(0.005f64..0.25, 1..=12),
        ctrl_pts in prop::collection::vec(
            [-20.0f32..20.0, -20.0f32..20.0, -20.0f32..20.0],
            2..=6
        )
    ) {
        let res = check_tween_and_curve3d_monotonicity(&step_dts, &ctrl_pts);
        prop_assert!(res.is_ok(), "{:?}", res.err());
    }
}
