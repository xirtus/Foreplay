// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the round-21 learned-prior refit receipts (final w=0.01 + trial w=0.05).

use serde_json::Value;

const FINAL: &str =
    include_str!("../../../docs/persona/research/ansur-ii-learned-prior-refit.json");
const W005: &str =
    include_str!("../../../docs/persona/research/ansur-ii-learned-prior-refit-w005.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("prior-refit probe number")
}

#[test]
fn pins_final_refit_convergence_and_aggregate() {
    let v: Value = serde_json::from_str(FINAL).expect("final refit JSON parses");
    assert_eq!(v["schema"], "foreplay.persona.ansur2-learned-prior-refit/1");
    assert_eq!(v["raw_data_committed"], false);
    assert_eq!(num(&v["model"]["weight"]), 0.01);
    assert_eq!(num(&v["model"]["sigma_floor"]), 0.02);

    let q = &v["fit_quality"];
    assert_eq!(q["n_attempted"], 40);
    assert_eq!(q["n_converged_max_train_le_0_5cm"], 40);
    assert_eq!(q["n_fallback_from_baseline_start"], 4);
    assert_eq!(num(&q["max_train_residual_cm"]["max"]), 0.012);
    assert_eq!(num(&q["elapsed_s_total"]), 440.613);

    let agg = &v["aggregate"];
    assert_eq!(num(&agg["width_depth_mean_median_cm"]), 2.482);
    assert_eq!(num(&agg["width_depth_mean_p90_cm"]), 4.27);
    assert_eq!(num(&agg["new_circ_mean_median_cm"]), 2.076);
    assert_eq!(num(&agg["new_circ_mean_p90_cm"]), 4.387);
    assert_eq!(num(&agg["stature_median_abs_error_cm"]), 0.0);
    assert_eq!(num(&agg["stature_p90_abs_error_cm"]), 0.001);

    let held = &v["heldout_after"];
    assert_eq!(num(&held["waist_breadth_cm"]["median_abs_error_cm"]), 0.765);
    assert_eq!(
        num(&held["waist_breadth_cm"]["median_relative_error_pct"]),
        2.528
    );
    assert_eq!(num(&held["chest_breadth_cm"]["median_abs_error_cm"]), 7.671);
    assert_eq!(num(&held["chest_breadth_cm"]["p90_abs_error_cm"]), 9.362);
    assert_eq!(num(&held["thigh_cm"]["median_abs_error_cm"]), 2.686);
    assert_eq!(num(&held["thigh_cm"]["p90_relative_error_pct"]), 9.043);

    assert_eq!(
        num(&v["comparison"]["direct_ridge_round20"]["width_depth_mean_median_cm"]),
        2.509
    );
    assert_eq!(
        num(&v["comparison"]["per_subject_fit_baseline"]["width_depth_mean_median_cm"]),
        2.4506666666666663
    );
}

#[test]
fn pins_preliminary_w005_trial() {
    let v: Value = serde_json::from_str(W005).expect("w0.05 refit JSON parses");
    assert_eq!(num(&v["model"]["weight"]), 0.05);
    assert_eq!(v["fit_quality"]["n_converged_max_train_le_0_5cm"], 36);
    assert_eq!(
        num(&v["fit_quality"]["max_train_residual_cm"]["max"]),
        6.154
    );
    assert_eq!(num(&v["aggregate"]["width_depth_mean_median_cm"]), 2.561);
    assert_eq!(num(&v["aggregate"]["width_depth_mean_p90_cm"]), 4.975);
    assert_eq!(num(&v["aggregate"]["new_circ_mean_median_cm"]), 2.213);
    assert_eq!(num(&v["aggregate"]["stature_p90_abs_error_cm"]), 0.598);
}
