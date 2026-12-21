// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the read-only ANSUR II landmark-matched surface-operator receipt.
//!
//! The Python probe (`scripts/probe_persona_ansur2_landmark_operator.py`)
//! needs local ANSUR CSVs and official MHR NPZ arrays and is not run by this
//! test. This test pins the aggregate receipt: the new operator definition,
//! old-versus-matched errors, the tiny hull/surface difference, and the
//! remaining-gap flags. The full precision is in the JSON.

use serde_json::Value;

const RAW: &str = include_str!("../../../docs/persona/research/ansur-ii-landmark-validation.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("landmark probe number")
}

#[test]
fn pins_landmark_operator_definition_and_six_fitted_states() {
    let v: Value = serde_json::from_str(RAW).expect("landmark probe JSON parses");
    assert_eq!(
        v["schema"],
        "foreplay.persona.ansur2-landmark-operator-probe/1"
    );
    assert_eq!(v["read_only"], true);
    assert_eq!(v["raw_data_committed"], false);

    let counts = &v["split"]["counts"];
    assert_eq!(counts["Male"]["heldout"], 825);
    assert_eq!(counts["Male"]["train"], 3257);
    assert_eq!(counts["Female"]["heldout"], 372);
    assert_eq!(counts["Female"]["train"], 1614);

    let op = &v["operator"];
    assert!(op["name"].as_str().unwrap().contains("surface-loop"));
    assert_eq!(op["landmark_slices"]["chest"]["height"], "chestheight");
    assert_eq!(
        op["landmark_slices"]["chest"]["circumference"],
        "chestcircumference"
    );
    assert_eq!(
        op["landmark_slices"]["waist"]["height"],
        "waistheightomphalion"
    );
    assert_eq!(
        op["landmark_slices"]["waist"]["circumference"],
        "waistcircumference"
    );
    assert_eq!(op["landmark_slices"]["hip"]["height"], "buttockheight");
    assert_eq!(
        op["landmark_slices"]["hip"]["circumference"],
        "buttockcircumference"
    );
    assert_eq!(op["remaining_unmatched"].as_array().unwrap().len(), 4);
    assert!(op["height_rule"].as_str().unwrap().contains("min_y"));

    let presets = v["six_mhr_presets"].as_array().unwrap();
    assert_eq!(presets.len(), 6);
    let keys: Vec<&str> = presets.iter().map(|p| p["key"].as_str().unwrap()).collect();
    assert_eq!(
        keys,
        [
            "male_under",
            "male_normal",
            "male_over",
            "female_under",
            "female_normal",
            "female_over"
        ]
    );
    let expected_n = [234, 234, 241, 115, 115, 116];
    for (p, n) in presets.iter().zip(expected_n) {
        assert_eq!(p["band_holdout_n"], n);
        assert!(num(&p["old_operator_target_max_delta_cm"]) <= 0.01);
        assert!(p["parts"].get("chest").is_some());
        assert!(p["parts"].get("waist").is_some());
        assert!(p["parts"].get("hip").is_some());
    }
    assert_eq!(num(&presets[0]["mhr_stature_cm"]), 174.08);
    assert_eq!(num(&presets[2]["mhr_stature_cm"]), 174.69);
    assert_eq!(num(&presets[5]["mhr_stature_cm"]), 163.27);
}

#[test]
fn pins_old_to_matched_errors_and_aggregate_regression() {
    let v: Value = serde_json::from_str(RAW).expect("landmark probe JSON parses");
    let by_key = |key: &str| -> &Value {
        v["six_mhr_presets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["key"] == key)
            .unwrap()
    };

    let male_over = by_key("male_over");
    for (part, old_med, old_p90, new_med, new_p90) in [
        ("chest", 15.45, 26.15, 27.278, 41.045),
        ("waist", 29.36, 43.66, 40.204, 54.712),
        ("hip", 31.82, 40.62, 26.433, 35.954),
    ] {
        let p = &male_over["parts"][part];
        assert_eq!(num(&p["old_operator"]["median_abs_error_cm"]), old_med);
        assert_eq!(num(&p["old_operator"]["p90_abs_error_cm"]), old_p90);
        assert_eq!(
            num(&p["matched_surface_loop"]["median_abs_error_cm"]),
            new_med
        );
        assert_eq!(num(&p["matched_surface_loop"]["p90_abs_error_cm"]), new_p90);
    }
    let normal = by_key("male_normal");
    assert_eq!(
        num(&normal["parts"]["chest"]["matched_surface_loop"]["median_abs_error_cm"]),
        6.812
    );
    assert_eq!(
        num(&normal["parts"]["hip"]["matched_surface_loop"]["median_abs_error_cm"]),
        6.625
    );
    let female_normal = by_key("female_normal");
    assert_eq!(
        num(&female_normal["parts"]["waist"]["matched_surface_loop"]["median_abs_error_cm"]),
        5.802
    );
    assert_eq!(
        num(&female_normal["parts"]["hip"]["matched_surface_loop"]["median_abs_error_cm"]),
        4.252
    );

    let agg = &v["aggregate"]["old_vs_matched"];
    assert_eq!(agg["cells"], 18);
    assert_eq!(agg["median_cells_improved"], 11);
    assert_eq!(agg["p90_cells_improved"], 10);
    assert_eq!(num(&agg["mean_old_median_abs_error_cm"]), 12.782);
    assert_eq!(num(&agg["mean_new_median_abs_error_cm"]), 13.643);
    assert_eq!(num(&agg["mean_old_p90_abs_error_cm"]), 22.551);
    assert_eq!(num(&agg["mean_new_p90_abs_error_cm"]), 24.293);
    assert_eq!(num(&agg["median_old_median_abs_error_cm"]), 8.603);
    assert_eq!(num(&agg["median_new_median_abs_error_cm"]), 9.378);
}

#[test]
fn pins_surface_vs_hull_smallness_and_secondary_widths() {
    let v: Value = serde_json::from_str(RAW).expect("landmark probe JSON parses");
    let agg = &v["aggregate"];
    assert_eq!(
        num(&agg["surface_vs_hull_same_loop"]["median_abs_difference_cm"]),
        0.157
    );
    assert_eq!(
        num(&agg["surface_vs_hull_same_loop"]["p90_abs_difference_cm"]),
        1.013
    );
    assert_eq!(agg["surface_vs_hull_same_loop"]["n_slices"], 3165);
    assert_eq!(agg["loop_count"]["n_slices"], 3165);
    assert_eq!(agg["loop_count"]["min"], 1);
    assert_eq!(num(&agg["loop_count"]["median"]), 3.0);
    assert_eq!(agg["loop_count"]["max"], 9);

    let male_over = v["six_mhr_presets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["key"] == "male_over")
        .unwrap();
    assert_eq!(
        num(&male_over["parts"]["chest"]["width"]["median_abs_error_cm"]),
        14.246
    );
    assert_eq!(
        num(&male_over["parts"]["chest"]["depth"]["median_abs_error_cm"]),
        10.299
    );
    assert_eq!(
        num(&male_over["parts"]["waist"]["width"]["median_abs_error_cm"]),
        12.261
    );
    assert_eq!(
        num(&male_over["parts"]["waist"]["depth"]["median_abs_error_cm"]),
        16.565
    );
    assert_eq!(
        male_over["parts"]["chest"]["area_cm2"]["median_abs_error_cm2"],
        765.591
    );
    assert_eq!(
        male_over["parts"]["chest"]["hull_of_same_loop"]["median_abs_error_cm"],
        27.126
    );
    assert_eq!(
        male_over["parts"]["chest"]["hull_at_ansur_height_old_algorithm"]["median_abs_error_cm"],
        26.222
    );
}
