// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the round-20 training-latent and learned measurement→latent receipts.

use serde_json::Value;

const TRAIN: &str = include_str!("../../../docs/persona/research/ansur-ii-train-prior-fits.json");
const MODEL: &str = include_str!("../../../docs/persona/research/ansur-ii-learned-prior.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("learned-prior probe number")
}

#[test]
fn pins_training_cohort_latent_fits() {
    let v: Value = serde_json::from_str(TRAIN).expect("training receipt parses");
    assert_eq!(v["schema"], "foreplay.persona.ansur2-train-prior-fits/1");
    assert_eq!(v["raw_data_committed"], false);
    let cohort = &v["training_cohort"];
    assert_eq!(cohort["n"], 40);
    assert_eq!(cohort["n_per_sex"], 20);
    assert_eq!(cohort["salt"], "foreplay-ansur2-r20-train");
    assert_eq!(cohort["n_heldout_subjects"], 0);
    assert_eq!(num(&cohort["stature_range_cm"][0]), 150.6);
    assert_eq!(num(&cohort["stature_range_cm"][1]), 189.7);
    assert!(
        cohort["source"]
            .as_str()
            .unwrap()
            .contains("training split")
    );

    let q = &v["fit_quality"];
    assert_eq!(q["n_attempted"], 40);
    assert_eq!(q["n_converged_max_train_le_0_5cm"], 40);
    assert_eq!(num(&q["max_train_residual_cm"]["max"]), 0.015);
    assert_eq!(num(&q["elapsed_s_total"]), 855.546);
    assert_eq!(q["bounds_hit_counts"]["scale_foot_length:min"], 18);
    assert_eq!(q["bounds_hit_counts"]["scale_neck_length:max"], 4);

    let summary = &v["latent_summary"];
    assert_eq!(summary.as_object().unwrap().len(), 31);
    assert_eq!(num(&summary["identity_00"]["mean"]), -0.692);
    assert_eq!(num(&summary["identity_00"]["std"]), 0.588);
    assert_eq!(num(&summary["scale_spine_length"]["std"]), 0.343);
    assert_eq!(num(&summary["scale_uparms"]["std"]), 0.0);
}

#[test]
fn pins_ridge_model_and_n40_direct_heldout() {
    let v: Value = serde_json::from_str(MODEL).expect("learned-model receipt parses");
    assert_eq!(v["schema"], "foreplay.persona.ansur2-learned-prior/1");
    assert_eq!(v["raw_data_committed"], false);

    let model = &v["model"];
    assert_eq!(model["training_n"], 40);
    assert_eq!(model["input_features"].as_array().unwrap().len(), 6);
    assert_eq!(model["selected_lambda"], 0.1);
    assert_eq!(num(&model["cv_width_depth_mean_median_cm"]["0.1"]), 2.389);
    assert_eq!(num(&model["cv_width_depth_mean_median_cm"]["100.0"]), 4.314);
    assert_eq!(model["ridge_weights_shape"][0], 6);
    assert_eq!(model["ridge_weights_shape"][1], 31);

    let d = &v["direct_ridge_heldout"];
    let agg = &d["aggregate"];
    assert_eq!(num(&agg["width_depth_mean_median_cm"]), 2.509);
    assert_eq!(num(&agg["width_depth_mean_p90_cm"]), 5.124);
    assert_eq!(num(&agg["new_circ_mean_median_cm"]), 1.904);
    assert_eq!(num(&agg["new_circ_mean_p90_cm"]), 4.836);
    assert_eq!(
        num(&d["round19_per_subject_fit_baseline_for_comparison"]["width_depth_mean_median_cm"]),
        2.451
    );
    assert_eq!(d["prediction_clipped_to_bounds_coordinates"], 17);
    assert_eq!(num(&d["stature"]["median_abs_error_cm"]), 0.015);
    assert_eq!(num(&d["stature"]["p90_abs_error_cm"]), 1.504);
    assert_eq!(
        num(&d["width_depth_heldout"]["chest_breadth_cm"]["median_abs_error_cm"]),
        6.361
    );
    assert_eq!(
        num(&d["width_depth_heldout"]["chest_breadth_cm"]["p90_abs_error_cm"]),
        12.136
    );
    assert_eq!(
        num(&d["width_depth_heldout"]["waist_breadth_cm"]["median_abs_error_cm"]),
        1.43
    );
    assert_eq!(
        num(&d["new_heldout_circumferences"]["calf_cm"]["median_abs_error_cm"]),
        1.864
    );
    assert_eq!(
        num(&d["new_heldout_circumferences"]["thigh_cm"]["median_abs_error_cm"]),
        2.017
    );
}

#[test]
fn pins_n20_secondary_validation_and_empirical_prior() {
    let v: Value = serde_json::from_str(MODEL).expect("learned-model receipt parses");
    let d = &v["direct_ridge_heldout_n20"];
    assert_eq!(d["heldout_n"], 20);
    assert_eq!(num(&d["aggregate"]["width_depth_mean_median_cm"]), 2.456);
    assert_eq!(num(&d["aggregate"]["width_depth_mean_p90_cm"]), 4.811);
    assert_eq!(num(&d["aggregate"]["new_circ_mean_median_cm"]), 1.98);
    assert_eq!(num(&d["aggregate"]["new_circ_mean_p90_cm"]), 4.128);
    assert_eq!(num(&d["stature"]["p90_abs_error_cm"]), 0.403);
    assert_eq!(
        num(&d["width_depth_heldout"]["chest_breadth_cm"]["median_abs_error_cm"]),
        7.53
    );
    assert_eq!(d["prediction_clipped_to_bounds_coordinates"], 6);
    assert_eq!(
        num(
            &d["round18_per_subject_fit_baseline_for_comparison"]["width_depth_mean_median_after_cm"]
        ),
        2.491
    );

    let prior = &v["global_empirical_prior"];
    assert_eq!(prior["parameter_names"].as_array().unwrap().len(), 31);
    assert_eq!(num(&prior["mean"][0]), -0.692);
    assert_eq!(num(&prior["sd"][0]), 0.588);
}
