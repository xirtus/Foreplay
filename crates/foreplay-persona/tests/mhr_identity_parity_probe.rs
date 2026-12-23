// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pin the read-only MHR v1.2.2 identity parity / City Crowds reach probe.
//!
//! The probe (`scripts/probe_persona_mhr_identity_v122.py`) needs the local
//! official MHR archives and is not run from this test. This test only checks
//! the committed, derived-numbers-only receipt at
//! `docs/persona/research/mhr-identity-parity-probe.json`: the vertex map and
//! identity equality, the 5/6 reach result, and the one bound-limited failure.
//! It is a guard against silently regenerating the receipt with different
//! assets, a different measurement operator, or a loosened threshold.

use serde_json::Value;

const RAW: &str = include_str!("../../../docs/persona/research/mhr-identity-parity-probe.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("probe JSON number")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("probe JSON array")
}

#[test]
fn pins_vertex_map_and_twenty_body_identity_equality() {
    let v: Value = serde_json::from_str(RAW).expect("probe JSON parses");
    assert_eq!(v["schema"], "foreplay.persona.mhr-identity-parity-probe/1");
    assert_eq!(v["read_only"], true);
    assert_eq!(v["assets_committed"], false);

    let inputs = &v["inputs"];
    assert_eq!(inputs["starter_glb"]["vertices"], 19455);
    assert_eq!(inputs["starter_glb"]["triangles"], 36874);
    assert_eq!(inputs["starter_glb"]["bytes"], 9157360);
    assert_eq!(
        inputs["starter_glb"]["sha256"],
        "e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708"
    );
    assert_eq!(
        inputs["mhr_common_zip"]["sha256"],
        "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724"
    );
    assert_eq!(
        inputs["mhr_lod1_zip"]["sha256"],
        "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e"
    );
    assert_eq!(
        inputs["city_crowds_ladder"]["sha256"],
        "3ffc7c69ee754fd648a2689bcd03dff6ae8e64480ec00914e5f6dab24e7119c2"
    );

    let map = &v["vertex_map"];
    assert_eq!(map["source_vertices"], 18439);
    assert_eq!(map["glb_vertices"], 19455);
    assert_eq!(map["bijective"], true);
    assert_eq!(map["extra_split_copies"], 1016);
    assert_eq!(map["duplicate_position_clusters"], 1003);
    assert_eq!(map["max_cluster_size"], 4);
    assert_eq!(map["pass"], true);
    assert!(num(&map["max_position_error_m"]) < 1e-6);

    let id = &v["identity_parity"];
    assert_eq!(id["controls_compared"], 20);
    assert_eq!(num(&id["unit_scale_npz_to_glb"]), 0.01);
    assert_eq!(id["pass"], true);
    assert!(num(&id["max_abs_error_m"]) < 1e-6);
    let per = arr(&id["per_control_max_abs_error_m"]);
    assert_eq!(per.len(), 20);
    for e in per {
        assert!(num(e) < 1e-6);
    }
    let rel = arr(&id["per_control_relative_error"]);
    assert_eq!(rel.len(), 20);
    for e in rel {
        assert!(num(e) < 1e-3);
    }
    // Evaluator self-check: the zero-pose numpy rest path returns the LOD1 base shape.
    assert!(num(&v["evaluator"]["neutral_skin_max_abs_error_m"]) < 1e-5);
}

#[test]
fn pins_five_of_six_reach_result_and_the_shoulder_limit_failure() {
    let v: Value = serde_json::from_str(RAW).expect("probe JSON parses");
    let fit = &v["fit"];
    assert_eq!(num(&fit["threshold_cm"]), 2.0);
    assert_eq!(fit["required_pass_tiers"], 5);
    assert_eq!(fit["identity_axes"], 20);
    assert_eq!(fit["skeleton_params"], 68);
    assert_eq!(fit["free_variables"], 81);
    assert_eq!(fit["total"], 6);
    assert_eq!(fit["pass"], true);
    assert_eq!(fit["pass_count"], 5);
    assert_eq!(arr(&fit["failing_tiers"]).len(), 1);
    assert_eq!(fit["failing_tiers"][0], "Female/UnderWeight");
    assert_eq!(fit["order"].as_array().unwrap().len(), 7);

    let tiers = arr(&fit["tiers"]);
    assert_eq!(tiers.len(), 6);
    let mut passes = 0;
    let mut labels = Vec::new();
    for t in tiers {
        labels.push(t["label"].as_str().unwrap().to_owned());
        let residual = arr(&t["residual_cm"]);
        assert_eq!(residual.len(), 7);
        let max_abs = residual
            .iter()
            .map(|x| num(x).abs())
            .fold(0.0_f64, f64::max);
        assert!((max_abs - num(&t["max_abs_residual_cm"])).abs() < 1e-3);
        let pass = max_abs <= 2.0 + 1e-9;
        assert_eq!(t["pass"].as_bool().unwrap(), pass);
        if pass {
            passes += 1;
        }
        // measured_fit == target + residual (numbers are rounded to 4 dp).
        for i in 0..7 {
            let got = num(&t["measured_fit_cm"][i]);
            let want = num(&t["target_cm"][i]) + num(&t["residual_cm"][i]);
            assert!(
                (got - want).abs() < 0.01,
                "tier {} measure {}: {got} vs {want}",
                t["key"],
                i
            );
        }
        let identity = arr(&t["identity20"]);
        assert_eq!(identity.len(), 20);
        for c in identity {
            assert!(num(c).abs() <= 3.0 + 1e-9);
        }
    }
    assert_eq!(
        labels,
        [
            "Male/UnderWeight",
            "Male/NormalWeight",
            "Male/OverWeight",
            "Female/UnderWeight",
            "Female/NormalWeight",
            "Female/OverWeight",
        ]
    );
    assert_eq!(passes, 5);

    let failed = tiers
        .iter()
        .find(|t| t["label"] == "Female/UnderWeight")
        .expect("Female UnderWeight tier present");
    assert_eq!(failed["pass"], false);
    let residual = arr(&failed["residual_cm"]);
    assert!(num(&residual[4]) > 2.0); // shoulder_joint_span
    for (i, r) in residual.iter().enumerate() {
        if i != 4 {
            assert!(
                num(r).abs() <= 2.0,
                "non-shoulder residual {i} = {}",
                num(r)
            );
        }
    }
    assert_eq!(failed["skeleton"]["scale_shoulder_width"], -0.2);
    let at_limit = arr(&failed["skeleton_at_limit"]);
    assert!(at_limit.iter().any(|x| {
        x["name"] == "scale_shoulder_width" && x["bound"] == "min" && num(&x["value"]) == -0.2
    }));

    let failure = &fit["failure_analysis"];
    assert_eq!(failure["tier"], "Female/UnderWeight");
    assert_eq!(failure["residual_measure"], "shoulder_joint_span");
    assert!((num(&failure["residual_cm"]) - 3.6746).abs() < 1e-3);
    assert_eq!(failure["binding_param"], "scale_shoulder_width");
    assert_eq!(failure["binding_value"], -0.2);
    assert_eq!(failure["binding_bound"], "min");
    let sens = arr(&failure["residual_measure_sensitivity_at_zero"]);
    assert_eq!(sens.len(), 1);
    assert_eq!(sens[0]["name"], "scale_shoulder_width");
    // Relaxing only that one bound reaches zero residual: the gap is the
    // published limit, not an identity/shape-expressiveness limit.
    let relaxed = &failure["relaxed_shoulder_width_fit"];
    assert!(num(&relaxed["scale_shoulder_width"]) < -0.2);
    assert!(num(&relaxed["max_abs_residual_cm"]) < 0.01);
}

#[test]
fn probe_receipt_is_small_and_contains_no_asset_bytes_or_local_paths() {
    assert!(
        RAW.len() < 64 * 1024,
        "probe receipt unexpectedly large: {}",
        RAW.len()
    );
    assert!(!RAW.contains("/Users/"));
    assert!(!RAW.contains("/tmp/"));
    // Derived numbers only: no glTF/NPZ payload markers.
    assert!(!RAW.contains("data:application"));
    assert!(!RAW.contains("base64"));
}
