// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the read-only ANSUR II external validation probe receipt.
//!
//! The probe (`scripts/probe_persona_ansur2_validation.py`) needs the public
//! ANSUR II CSVs (plus local official MHR arrays for the optional macro
//! envelope) and is not run from this test. This test pins the committed
//! aggregate-only receipt: dataset hashes/split, the clearly non-like-for-like
//! preset errors, the baseline and coverage numbers. It also guards the
//! definition-mismatch flags so a future edit cannot turn shoulder joint span
//! into an ANSUR-equivalent error by accident.

use serde_json::Value;

const RAW: &str = include_str!("../../../docs/persona/research/ansur-ii-validation.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("probe JSON number")
}

#[test]
fn pins_ansur_dataset_hashes_split_and_train_summary() {
    let v: Value = serde_json::from_str(RAW).expect("ANSUR probe JSON parses");
    assert_eq!(v["schema"], "foreplay.persona.ansur2-validation-probe/1");
    assert_eq!(v["read_only"], true);
    assert_eq!(v["raw_data_committed"], false);

    let files = &v["sources"]["csv_files"];
    assert_eq!(
        files["Male"]["sha256"],
        "0547aea0170e5293de519389981135e75803f02e6d40c77ace740decc0caac64"
    );
    assert_eq!(files["Male"]["bytes"], 2000794);
    assert_eq!(files["Male"]["rows"], 4082);
    assert_eq!(
        files["Female"]["sha256"],
        "ed7e800aa97a4d42f8286b988be2fe1883a2e789588169db959864b707d1757a"
    );
    assert_eq!(files["Female"]["bytes"], 976573);
    assert_eq!(files["Female"]["rows"], 1986);

    let split = &v["split"]["counts"];
    assert_eq!(split["Male"]["heldout"], 825);
    assert_eq!(split["Male"]["train"], 3257);
    assert_eq!(split["Female"]["heldout"], 372);
    assert_eq!(split["Female"]["train"], 1614);

    let male = &v["ansur_summary_train"]["Male"]["measures_cm"];
    assert_eq!(male["stature_cm"]["p50"], 175.5);
    assert_eq!(male["chest_cm"]["p50"], 105.6);
    assert_eq!(male["waist_cm"]["p50"], 93.5);
    assert_eq!(male["hip_cm"]["p50"], 101.7);
    assert_eq!(male["biacromial_cm"]["p50"], 41.5);
    assert_eq!(male["bideltoid_cm"]["p50"], 51.0);
    assert_eq!(male["acromion_radiale_cm"]["p50"], 33.5);
    assert_eq!(male["radiale_stylion_cm"]["p50"], 26.7);
}

#[test]
fn pins_preset_heldout_errors_baseline_and_coverage() {
    let v: Value = serde_json::from_str(RAW).expect("ANSUR probe JSON parses");
    let presets = v["preset_comparisons"].as_array().unwrap();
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
    let male_normal = presets.iter().find(|p| p["key"] == "male_normal").unwrap();
    assert_eq!(male_normal["band_holdout_n"], 234);
    let chest = &male_normal["core"]["chest_cm"];
    assert_eq!(num(&chest["median_abs_error_cm"]), 8.35);
    assert_eq!(num(&chest["p90_abs_error_cm"]), 17.95);
    assert_eq!(num(&chest["preset_train_percentile"]), 78.876);
    assert_eq!(num(&chest["median_relative_error_pct"]), 7.535);
    assert_eq!(
        num(&male_normal["core"]["waist_cm"]["median_abs_error_cm"]),
        7.9
    );
    assert_eq!(
        num(&male_normal["core"]["waist_cm"]["p90_abs_error_cm"]),
        16.02
    );
    assert_eq!(
        num(&male_normal["core"]["hip_cm"]["median_abs_error_cm"]),
        4.94
    );

    let male_over = presets.iter().find(|p| p["key"] == "male_over").unwrap();
    assert_eq!(
        num(&male_over["core"]["waist_cm"]["median_abs_error_cm"]),
        29.36
    );
    assert_eq!(
        num(&male_over["core"]["waist_cm"]["p90_abs_error_cm"]),
        43.66
    );
    assert_eq!(
        num(&male_over["core"]["hip_cm"]["median_abs_error_cm"]),
        31.82
    );
    assert_eq!(
        num(&male_over["core"]["chest_cm"]["preset_train_percentile"]),
        95.149
    );

    let ranges = &v["aggregate_preset_error_ranges"];
    assert_eq!(num(&ranges["chest_cm"]["median_abs_error_cm_min"]), 5.44);
    assert_eq!(num(&ranges["chest_cm"]["median_abs_error_cm_max"]), 15.45);
    assert_eq!(num(&ranges["waist_cm"]["median_abs_error_cm_max"]), 29.36);
    assert_eq!(num(&ranges["hip_cm"]["p90_abs_error_cm_max"]), 40.62);

    let baseline = &v["height_ols_baseline"]["Male"]["targets"]["chest_cm"];
    assert_eq!(num(&baseline["median_abs_error_cm"]), 6.054);
    assert_eq!(num(&baseline["p90_abs_error_cm"]), 14.08);
    assert_eq!(num(&baseline["median_relative_error_pct"]), 5.859);

    let coverage = &v["coverage_heldout"];
    assert_eq!(
        num(&coverage["Male"]["same_sex_preset_envelope"]["fraction_all3_girths_inside"]),
        0.571
    );
    assert_eq!(
        num(&coverage["Female"]["same_sex_preset_envelope"]["fraction_all3_girths_inside"]),
        0.804
    );
    assert_eq!(
        num(&coverage["Male"]["same_sex_preset_envelope"]["fraction_stature_inside"]),
        0.044
    );
    assert_eq!(
        num(&coverage["Male"]["nearest_preset_rms_z"]["median"]),
        0.675
    );
    assert_eq!(num(&coverage["Male"]["nearest_preset_rms_z"]["p90"]), 1.181);
}

#[test]
fn pins_definition_mismatch_flags_and_macro_envelope() {
    let v: Value = serde_json::from_str(RAW).expect("ANSUR probe JSON parses");
    let defs = &v["definitions"];
    assert!(
        defs["shoulder_joint_span"]
            .as_str()
            .unwrap()
            .contains("joint-origin")
    );
    assert!(defs["waist"].as_str().unwrap().contains("omphalion"));
    assert_eq!(v["alignment"]["core"]["stature"], "proxy");
    assert_eq!(v["alignment"]["core"]["chest_girth"], "not_like_for_like");

    for preset in v["preset_comparisons"].as_array().unwrap() {
        let adj = &preset["definition_adjacent"];
        assert_eq!(adj["shoulder_joint_span_cm"]["comparable"], false);
        assert_eq!(adj["upper_arm_length_cm"]["comparable"], false);
        assert_eq!(adj["lower_arm_length_cm"]["comparable"], false);
        let shoulder = &adj["shoulder_joint_span_cm"]["candidates"];
        assert!(shoulder.get("biacromial_cm").is_some());
        assert!(shoulder.get("bideltoid_cm").is_some());
        let upper = &adj["upper_arm_length_cm"]["candidates"];
        assert!(upper.get("acromion_radiale_cm").is_some());
        assert!(upper.get("shoulder_elbow_cm").is_some());
    }

    let macro_default = &v["macro_default"];
    assert_eq!(
        macro_default["measurements_cm"].as_array().unwrap().len(),
        7
    );
    assert_eq!(num(&macro_default["measurements_cm"][0]), 172.681);
    assert_eq!(
        num(
            &macro_default["percentiles_train"]["Male"]["stature"]["ansur_percentiles"]["stature_cm"]
        ),
        34.111
    );
    assert_eq!(
        num(
            &macro_default["percentiles_train"]["Male"]["shoulder_joint_span"]["ansur_percentiles"]
                ["biacromial_cm"]
        ),
        0.061
    );

    let envelope = &v["macro_fixture_envelope"];
    assert_eq!(envelope["cases"], 69);
    assert_eq!(num(&envelope["range"]["stature"]["min"]), 152.535);
    assert_eq!(num(&envelope["range"]["stature"]["max"]), 192.887);
    assert_eq!(
        num(&envelope["coverage_heldout"]["Male"]["fraction_all4_inside_envelope"]),
        0.989
    );
    assert_eq!(
        num(&envelope["coverage_heldout"]["Female"]["fraction_all4_inside_envelope"]),
        0.941
    );
    assert_eq!(
        envelope["coverage_heldout"]["Female"]["p5_p95_inside_envelope"]["stature"],
        false
    );
}

#[test]
fn pins_persona_body_preset_comparisons_and_mirrors_the_rust_table() {
    use foreplay_persona::PersonaBodyPreset;

    let v: Value = serde_json::from_str(RAW).expect("ANSUR probe JSON parses");
    let entries = v["persona_body_preset_comparisons"]
        .as_array()
        .expect("persona presets array");
    assert_eq!(entries.len(), 6);
    assert_eq!(
        v["persona_body_preset_source"],
        "crates/foreplay-persona/src/body_mhr.rs PersonaBodyPreset::measurements() (six calibrated reference-character presets)"
    );
    assert_eq!(
        entries[0]["key"], "female_petite_slender",
        "order must match PersonaBodyPreset::ALL"
    );
    for (entry, preset) in entries.iter().zip(PersonaBodyPreset::ALL) {
        let m = preset.measurements();
        let got = &entry["measurements_cm"];
        assert_eq!(num(&got["stature_cm"]), f64::from(m.height_cm));
        assert_eq!(num(&got["chest_cm"]), f64::from(m.chest_cm));
        assert_eq!(num(&got["waist_cm"]), f64::from(m.waist_cm));
        assert_eq!(num(&got["hips_cm"]), f64::from(m.hips_cm));
        assert_eq!(num(&got["inseam_cm"]), f64::from(m.inseam_cm));
        assert_eq!(
            num(&got["shoulder_width_cm"]),
            f64::from(m.shoulder_width_cm)
        );
        assert_eq!(num(&got["arm_length_cm"]), f64::from(m.arm_length_cm));
    }

    let petite = &entries[0];
    assert_eq!(petite["band_holdout_n"], 88);
    assert_eq!(
        num(&petite["comparisons"]["chest_cm"]["median_abs_error_cm"]),
        13.25
    );
    assert_eq!(
        num(&petite["comparisons"]["waist_cm"]["median_abs_error_cm"]),
        24.85
    );
    assert_eq!(
        num(&petite["comparisons"]["shoulder_width_cm"]["median_abs_error_cm"]),
        0.85
    );
    assert_eq!(
        num(&petite["comparisons"]["arm_length_cm"]["median_abs_error_cm"]),
        1.25
    );
    let athletic = &entries[4];
    assert_eq!(
        num(&athletic["comparisons"]["shoulder_width_cm"]["median_abs_error_cm"]),
        8.0
    );

    let ranges = &v["aggregate_persona_preset_error_ranges"];
    assert_eq!(num(&ranges["chest_cm"]["median_abs_error_cm_min"]), 6.3);
    assert_eq!(num(&ranges["chest_cm"]["median_abs_error_cm_max"]), 16.3);
    assert_eq!(
        num(&ranges["shoulder_width_cm"]["median_abs_error_cm_max"]),
        9.9
    );
    assert_eq!(
        num(&ranges["arm_length_cm"]["median_relative_error_pct_min"]),
        2.312
    );
    assert_eq!(
        num(&ranges["arm_length_cm"]["median_relative_error_pct_max"]),
        3.846
    );
}
