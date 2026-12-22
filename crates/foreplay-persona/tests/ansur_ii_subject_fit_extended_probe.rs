// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the round-19 expanded per-subject fit + new held-out measure receipt.
//!
//! The probe needs local official MHR arrays, public ANSUR CSVs and SciPy and
//! is not run here. This test pins the aggregate receipt: the disjoint n=40
//! cohort, replicated width/depth improvement, new held-out circumferences
//! (thigh/calf/wrist) and definition-adjacent limb-length comparators.

use serde_json::Value;

const RAW: &str = include_str!("../../../docs/persona/research/ansur-ii-subject-fit-extended.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("extended subject-fit probe number")
}

#[test]
fn pins_expanded_cohort_solver_and_convergence() {
    let v: Value = serde_json::from_str(RAW).expect("extended JSON parses");
    assert_eq!(
        v["schema"],
        "foreplay.persona.ansur2-subject-fit-extended/1"
    );
    assert_eq!(v["read_only"], true);
    assert_eq!(v["raw_data_committed"], false);

    let pilot = &v["pilot"];
    assert_eq!(pilot["n"], 40);
    assert_eq!(pilot["n_per_sex"], 20);
    assert_eq!(pilot["sex_counts"]["Male"], 20);
    assert_eq!(pilot["sex_counts"]["Female"], 20);
    assert_eq!(num(&pilot["stature_range_cm"][0]), 150.1);
    assert_eq!(num(&pilot["stature_range_cm"][1]), 189.7);
    assert_eq!(pilot["overlap_with_round18_pilot_n"], 0);
    assert_eq!(pilot["disjoint_from_round18_pilot"], true);

    let problem = &v["fit_problem"];
    assert_eq!(problem["free_variables"], 31);
    assert_eq!(problem["identity_axes"], 20);
    assert_eq!(problem["heldout_measures"].as_array().unwrap().len(), 9);
    assert_eq!(problem["definition_adjacent"].as_array().unwrap().len(), 4);

    let quality = &v["fit_quality"];
    assert_eq!(quality["n_attempted"], 40);
    assert_eq!(quality["n_converged_max_train_le_0_5cm"], 40);
    assert_eq!(num(&quality["max_train_residual_cm"]["median"]), 0.0);
    assert_eq!(num(&quality["max_train_residual_cm"]["p90"]), 0.003);
    assert_eq!(num(&quality["max_train_residual_cm"]["max"]), 0.017);
    assert_eq!(num(&quality["elapsed_s_total"]), 707.775);
    assert_eq!(quality["nfev_max"], 60);
    assert_eq!(quality["bounds_hit_counts"]["scale_foot_length:min"], 17);
}

#[test]
fn pins_width_depth_replication_and_chest_breadth_regression() {
    let v: Value = serde_json::from_str(RAW).expect("extended JSON parses");
    let agg = &v["aggregate"];
    assert_eq!(agg["width_depth_fields_improved_median"], 5);
    assert_eq!(agg["width_depth_fields_improved_p90"], 6);
    assert_eq!(num(&agg["width_depth_mean_median_before_cm"]), 4.961);
    assert_eq!(num(&agg["width_depth_mean_median_after_cm"]), 2.451);
    assert_eq!(num(&agg["width_depth_mean_p90_before_cm"]), 11.681);
    assert_eq!(num(&agg["width_depth_mean_p90_after_cm"]), 4.301);

    let before = &v["width_depth_heldout_before"];
    let after = &v["width_depth_heldout_after"];
    // chest breadth: median gets worse, P90 improves
    assert_eq!(
        num(&before["chest_breadth_cm"]["median_abs_error_cm"]),
        6.354
    );
    assert_eq!(
        num(&after["chest_breadth_cm"]["median_abs_error_cm"]),
        7.428
    );
    assert_eq!(num(&before["chest_breadth_cm"]["p90_abs_error_cm"]), 26.732);
    assert_eq!(num(&after["chest_breadth_cm"]["p90_abs_error_cm"]), 9.608);
    assert_eq!(
        num(&after["chest_breadth_cm"]["median_relative_error_pct"]),
        26.018
    );

    assert_eq!(
        num(&before["waist_breadth_cm"]["median_abs_error_cm"]),
        6.743
    );
    assert_eq!(
        num(&after["waist_breadth_cm"]["median_abs_error_cm"]),
        0.825
    );
    assert_eq!(
        num(&after["waist_breadth_cm"]["median_relative_error_pct"]),
        2.745
    );
    assert_eq!(num(&before["waist_depth_cm"]["p90_abs_error_cm"]), 10.56);
    assert_eq!(num(&after["waist_depth_cm"]["p90_abs_error_cm"]), 3.24);
    assert_eq!(num(&before["hip_breadth_cm"]["median_abs_error_cm"]), 6.419);
    assert_eq!(num(&after["hip_breadth_cm"]["median_abs_error_cm"]), 1.948);
    assert_eq!(
        num(&before["buttock_depth_cm"]["median_abs_error_cm"]),
        2.069
    );
    assert_eq!(
        num(&after["buttock_depth_cm"]["median_abs_error_cm"]),
        1.045
    );
}

#[test]
fn pins_new_heldout_circumferences_and_limb_comparators() {
    let v: Value = serde_json::from_str(RAW).expect("extended JSON parses");
    let agg = &v["aggregate"];
    assert_eq!(agg["new_circ_fields_improved_median"], 3);
    assert_eq!(agg["new_circ_fields_improved_p90"], 3);
    assert_eq!(num(&agg["new_circ_mean_median_before_cm"]), 2.891);
    assert_eq!(num(&agg["new_circ_mean_median_after_cm"]), 2.083);
    assert_eq!(num(&agg["new_circ_mean_p90_before_cm"]), 6.998);
    assert_eq!(num(&agg["new_circ_mean_p90_after_cm"]), 4.766);

    let before = &v["new_heldout_circumferences_before"];
    let after = &v["new_heldout_circumferences_after"];
    let change = &v["new_heldout_circumference_improvement"];
    assert_eq!(num(&before["thigh_cm"]["median_abs_error_cm"]), 4.747);
    assert_eq!(num(&after["thigh_cm"]["median_abs_error_cm"]), 2.413);
    assert_eq!(change["thigh_cm"]["subjects_improved"], 28);
    assert_eq!(num(&before["calf_cm"]["median_abs_error_cm"]), 2.049);
    assert_eq!(num(&after["calf_cm"]["median_abs_error_cm"]), 2.013);
    assert_eq!(change["calf_cm"]["subjects_improved"], 23);
    assert_eq!(num(&before["wrist_cm"]["median_abs_error_cm"]), 1.878);
    assert_eq!(num(&after["wrist_cm"]["median_abs_error_cm"]), 1.824);
    assert_eq!(change["wrist_cm"]["subjects_improved"], 32);
    assert_eq!(num(&after["wrist_cm"]["median_relative_error_pct"]), 11.157);

    let limbs = &v["definition_adjacent_limb_lengths_improvement"];
    assert_eq!(
        num(&limbs["upper_arm_joint_cm"]["median_abs_before_cm"]),
        6.07
    );
    assert_eq!(
        num(&limbs["upper_arm_joint_cm"]["median_abs_after_cm"]),
        6.07
    );
    assert_eq!(
        num(&limbs["shoulder_joint_span_cm"]["median_abs_before_cm"]),
        4.078
    );
    assert_eq!(
        num(&limbs["shoulder_joint_span_cm"]["median_abs_after_cm"]),
        3.349
    );
    assert_eq!(limbs["shoulder_joint_span_cm"]["subjects_improved"], 28);

    let gaps = v["measurement_definitions"]["not_implemented_gaps"]
        .as_array()
        .unwrap();
    assert_eq!(gaps.len(), 4);
    assert!(
        gaps[0]
            .as_str()
            .unwrap()
            .contains("bicepscircumferenceflexed")
    );
    assert!(
        gaps[1]
            .as_str()
            .unwrap()
            .contains("no knee or elbow circumference")
    );
    assert!(gaps[2].as_str().unwrap().contains("infrathyroid"));
}
