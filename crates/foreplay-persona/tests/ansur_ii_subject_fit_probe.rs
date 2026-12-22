// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the round-18 per-subject MHR fit pilot receipts.
//!
//! The probes need local official MHR arrays, public ANSUR CSVs and SciPy and
//! are not run by this test. This test pins the aggregate receipts: setup,
//! training fit, held-out width/depth improvement and the leave-one-girth-out
//! held-out check.

use serde_json::Value;

const MAIN: &str = include_str!("../../../docs/persona/research/ansur-ii-subject-fit-pilot.json");
const LOO: &str =
    include_str!("../../../docs/persona/research/ansur-ii-subject-fit-loo-pilot.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("subject-fit probe number")
}

#[test]
fn pins_subject_fit_pilot_setup_solver_and_training_fit() {
    let v: Value = serde_json::from_str(MAIN).expect("subject-fit JSON parses");
    assert_eq!(v["schema"], "foreplay.persona.ansur2-subject-fit-pilot/1");
    assert_eq!(v["read_only"], true);
    assert_eq!(v["raw_data_committed"], false);

    let pilot = &v["pilot"];
    assert_eq!(pilot["n"], 20);
    assert_eq!(pilot["n_per_sex"], 10);
    assert_eq!(pilot["sex_counts"]["Male"], 10);
    assert_eq!(pilot["sex_counts"]["Female"], 10);
    assert_eq!(num(&pilot["stature_range_cm"][0]), 152.0);
    assert_eq!(num(&pilot["stature_range_cm"][1]), 186.7);

    let problem = &v["fit_problem"];
    assert_eq!(problem["identity_axes"], 20);
    assert_eq!(problem["free_variables"], 31);
    assert_eq!(problem["skeleton_subset"].as_array().unwrap().len(), 11);
    assert_eq!(problem["target_measures"].as_array().unwrap().len(), 4);
    assert_eq!(problem["heldout_measures"].as_array().unwrap().len(), 6);
    assert_eq!(problem["identity_bounds"][0], -3.0);
    assert_eq!(problem["identity_bounds"][1], 3.0);

    let agg = &v["aggregate"];
    assert_eq!(agg["n_attempted"], 20);
    assert_eq!(agg["n_converged_max_train_le_0_5cm"], 20);
    assert_eq!(num(&agg["max_train_residual_cm"]["median"]), 0.0);
    assert_eq!(num(&agg["max_train_residual_cm"]["p90"]), 0.001);
    assert_eq!(num(&agg["max_train_residual_cm"]["max"]), 0.008);
    assert_eq!(num(&agg["elapsed_s_total"]), 339.168);

    let before = &v["fit_measurements_train_before"];
    assert_eq!(num(&before["waist_cm"]["median_abs_error_cm"]), 15.737);
    assert_eq!(num(&before["hip_cm"]["median_abs_error_cm"]), 10.449);
    for key in ["stature_cm", "chest_cm", "waist_cm", "hip_cm"] {
        assert_eq!(
            num(&v["fit_measurements_train_after"][key]["median_abs_error_cm"]),
            0.0
        );
    }
}

#[test]
fn pins_heldout_width_depth_improvement() {
    let v: Value = serde_json::from_str(MAIN).expect("subject-fit JSON parses");
    let before = &v["heldout_measures_before"];
    let after = &v["heldout_measures_after"];

    assert_eq!(num(&before["chest_breadth_cm"]["p90_abs_error_cm"]), 28.444);
    assert_eq!(num(&after["chest_breadth_cm"]["p90_abs_error_cm"]), 9.155);
    assert_eq!(
        num(&after["chest_breadth_cm"]["median_relative_error_pct"]),
        23.025
    );
    assert_eq!(
        num(&before["waist_breadth_cm"]["median_abs_error_cm"]),
        5.837
    );
    assert_eq!(
        num(&after["waist_breadth_cm"]["median_abs_error_cm"]),
        0.958
    );
    assert_eq!(num(&before["waist_breadth_cm"]["p90_abs_error_cm"]), 11.061);
    assert_eq!(num(&after["waist_breadth_cm"]["p90_abs_error_cm"]), 2.237);
    assert_eq!(num(&after["hip_breadth_cm"]["median_abs_error_cm"]), 2.629);
    assert_eq!(
        num(&after["buttock_depth_cm"]["median_abs_error_cm"]),
        1.429
    );

    let agg = &v["aggregate"];
    assert_eq!(
        num(&agg["heldout_median_error_mean_across_6_fields_before_cm"]),
        4.652
    );
    assert_eq!(
        num(&agg["heldout_median_error_mean_across_6_fields_after_cm"]),
        2.491
    );
    assert_eq!(
        num(&agg["heldout_p90_error_mean_across_6_fields_before_cm"]),
        12.491
    );
    assert_eq!(
        num(&agg["heldout_p90_error_mean_across_6_fields_after_cm"]),
        4.123
    );
    assert_eq!(agg["heldout_fields_improved_median"], 6);
    assert_eq!(agg["heldout_fields_improved_p90"], 6);
    assert_eq!(
        v["heldout_improvement_per_field"]["waist_breadth_cm"]["subjects_improved"],
        19
    );
}

#[test]
fn pins_leave_one_girth_out_pilot() {
    let v: Value = serde_json::from_str(LOO).expect("LOO JSON parses");
    assert_eq!(
        v["schema"],
        "foreplay.persona.ansur2-subject-fit-loo-pilot/1"
    );
    assert_eq!(v["pilot"]["n"], 20);
    assert_eq!(v["pilot"]["heldout_counts"]["chest_cm"], 7);
    assert_eq!(v["pilot"]["heldout_counts"]["waist_cm"], 7);
    assert_eq!(v["pilot"]["heldout_counts"]["hip_cm"], 6);

    let result = &v["heldout_girth_results"];
    assert_eq!(num(&result["neutral_median_abs_error_cm"]), 12.745);
    assert_eq!(num(&result["after_median_abs_error_cm"]), 3.988);
    assert_eq!(num(&result["neutral_p90_abs_error_cm"]), 26.063);
    assert_eq!(num(&result["after_p90_abs_error_cm"]), 15.0);
    assert_eq!(result["subjects_improved"], 15);

    let chest = &result["by_withheld_girth"]["chest_cm"];
    assert_eq!(chest["n"], 7);
    assert_eq!(num(&chest["neutral_median_abs_error_cm"]), 9.278);
    assert_eq!(num(&chest["after_median_abs_error_cm"]), 4.086);
    let waist = &result["by_withheld_girth"]["waist_cm"];
    assert_eq!(num(&waist["neutral_median_abs_error_cm"]), 17.02);
    assert_eq!(num(&waist["after_median_abs_error_cm"]), 7.674);
    let hip = &result["by_withheld_girth"]["hip_cm"];
    assert_eq!(num(&hip["after_median_abs_error_cm"]), 3.612);

    assert_eq!(v["fit_quality"]["n_converged_max_train_le_0_5cm"], 20);
    assert_eq!(
        num(&v["fit_quality"]["max_train_residual_cm"]["max"]),
        0.002
    );
}
