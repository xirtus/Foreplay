// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Native Rust MHR static evaluator parity against the 69 Humanoit macro
//! cases (official PyTorch reference, derived sampled vertex fixture).
//!
//! The official MHR models are local-only and NOT committed. These tests run
//! only when the local NPZ paths are provided; otherwise they print a skip
//! message and return. Set:
//!
//!   FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz
//!   FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz
//!
//! Optional full-mesh reference (all 69 × 18,439 vertices as little-endian
//! f32 metres, made by the official `mhr 1.2.2` torch runtime):
//!
//!   FOREPLAY_MHR_STATIC_FULL_REFERENCE_F32=/tmp/mhr-static-reference-f32.bin
//!
//! With that variable the test compares every vertex of every case, not only
//! the 64 committed sample indices. The release-only timing test asserts the
//! 5 ms gate; debug builds skip the timing measurement.

use std::path::PathBuf;

use foreplay_persona::humanoit_macro::HumanoitMacroState;
use foreplay_persona::mhr_static::{MHR_STATIC_VERTEX_COUNT, MhrStaticModel};
use serde_json::Value;

const MACRO_FIXTURES: &str =
    include_str!("../../../docs/persona/research/humanoit-macro-parity-fixtures.json");
const VERTEX_FIXTURE: &str =
    include_str!("../../../docs/persona/research/mhr-static-parity-fixture.json");

const VERTEX_ERROR_GATE_M: f64 = 0.0005; // 0.5 mm

fn local_assets() -> Option<(PathBuf, PathBuf)> {
    let rig = std::env::var_os("FOREPLAY_MHR_RIG_NPZ")?;
    let lod = std::env::var_os("FOREPLAY_MHR_LOD1_NPZ")?;
    Some((PathBuf::from(rig), PathBuf::from(lod)))
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("number array")
        .iter()
        .map(|v| v.as_f64().expect("number") as f32)
        .collect()
}

/// Compare one evaluation against the committed sampled vertices and
/// aggregate fields. Returns the worst absolute component error (metres).
fn compare_sample(
    case_expected: &Value,
    vertices: &[bevy_math::Vec3],
    sample_indices: &[u64],
) -> f64 {
    let samples = case_expected["sample_vertices_m"].as_array().unwrap();
    assert_eq!(samples.len(), sample_indices.len());
    let mut worst = 0.0_f64;
    for (sample, &index) in samples.iter().zip(sample_indices) {
        let p = vertices[index as usize];
        let want = sample.as_array().unwrap();
        for (k, coordinate) in [p.x, p.y, p.z].into_iter().enumerate() {
            let error = (f64::from(coordinate) - want[k].as_f64().unwrap()).abs();
            worst = worst.max(error);
        }
    }
    worst
}

#[test]
fn native_static_evaluator_matches_69_humanoit_macro_cases() {
    let Some((rig, lod)) = local_assets() else {
        eprintln!(
            "SKIP mhr_static parity: set FOREPLAY_MHR_RIG_NPZ and FOREPLAY_MHR_LOD1_NPZ \
             to the local official MHR v1.2.2 rig.npz / lod1.npz"
        );
        return;
    };
    let model = MhrStaticModel::load(&rig, &lod).expect("load local official MHR v1.2.2 arrays");
    assert_eq!(model.vertex_count(), MHR_STATIC_VERTEX_COUNT);
    assert_eq!(model.joint_count(), 127);

    let macro_fixture: Value = serde_json::from_str(MACRO_FIXTURES).unwrap();
    let vertex_fixture: Value = serde_json::from_str(VERTEX_FIXTURE).unwrap();
    assert_eq!(
        vertex_fixture["schema"],
        "foreplay.persona.mhr-static-parity-fixture/1"
    );
    assert_eq!(vertex_fixture["vertex_count"], 18439);
    let sample_indices: Vec<u64> = vertex_fixture["sample_vertex_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(sample_indices.len(), 64);

    let macro_cases = macro_fixture["cases"].as_array().unwrap();
    let cases = vertex_fixture["cases"].as_array().unwrap();
    assert_eq!(macro_cases.len(), 69);
    assert_eq!(cases.len(), 69);

    let mut worst_direct = 0.0_f64;
    let mut worst_via_state = 0.0_f64;
    let mut checked = 0usize;
    for (i, (macro_case, case_expected)) in macro_cases.iter().zip(cases).enumerate() {
        assert_eq!(macro_case["name"], case_expected["name"]);
        let identity = floats(&macro_case["identity"]);
        let skeleton = floats(&macro_case["skeleton"]);
        assert_eq!(identity.len(), 45);
        assert_eq!(skeleton.len(), 68);

        // (a) evaluator directly on the fixture's upstream-JS mapping output.
        let direct = model
            .evaluate_identity_skeleton(&identity, &skeleton)
            .expect("evaluate fixture case");
        assert_eq!(direct.vertex_count(), MHR_STATIC_VERTEX_COUNT);
        let e = compare_sample(case_expected, &direct.vertices_m, &sample_indices);
        worst_direct = worst_direct.max(e);
        assert!(
            e <= VERTEX_ERROR_GATE_M,
            "case {} direct max abs error {} m exceeds 0.5 mm",
            macro_case["name"],
            e
        );

        // (b) end-to-end A2: values -> HumanoitMacroState -> mhr_mapping() -> evaluator.
        let mut state = HumanoitMacroState::default();
        let values = macro_case["values"].as_array().unwrap();
        assert_eq!(values.len(), 29);
        for (k, value) in values.iter().enumerate() {
            let id = macro_fixture["control_order"][k]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            state.set(id, value.as_f64().unwrap() as f32).unwrap();
        }
        let via_state = model
            .evaluate_mapping(&state.mhr_mapping())
            .expect("evaluate mapping from state");
        let e = compare_sample(case_expected, &via_state.vertices_m, &sample_indices);
        worst_via_state = worst_via_state.max(e);
        assert!(
            e <= VERTEX_ERROR_GATE_M,
            "case {} state->mapping max abs error {} m exceeds 0.5 mm",
            macro_case["name"],
            e
        );

        // Bbox sanity (metres) up to the same 0.5 mm gate.
        for axis in 0..3 {
            let min_want = case_expected["bbox_min_m"][axis].as_f64().unwrap();
            let max_want = case_expected["bbox_max_m"][axis].as_f64().unwrap();
            let mut min_got = f64::INFINITY;
            let mut max_got = f64::NEG_INFINITY;
            for p in &direct.vertices_m {
                let c = f64::from([p.x, p.y, p.z][axis]);
                min_got = min_got.min(c);
                max_got = max_got.max(c);
            }
            assert!((min_got - min_want).abs() <= VERTEX_ERROR_GATE_M);
            assert!((max_got - max_want).abs() <= VERTEX_ERROR_GATE_M);
        }
        checked += 1;
        let _ = i;
    }
    println!(
        "Rust MHR static evaluator vs official torch-derived fixture: {checked} cases, \
         direct worst {:.3e} m, state->mapping worst {:.3e} m (gate 5e-4 m)",
        worst_direct, worst_via_state
    );
    assert!(worst_direct <= VERTEX_ERROR_GATE_M && worst_via_state <= VERTEX_ERROR_GATE_M);

    // Optional: every vertex of every case, from a local full reference.
    if let Some(path) = std::env::var_os("FOREPLAY_MHR_STATIC_FULL_REFERENCE_F32") {
        let bytes = std::fs::read(&path).expect("read full reference f32 file");
        let expected_floats = bytes.len() / 4;
        assert_eq!(expected_floats, 69 * 18439 * 3);
        let expected: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut worst_full = 0.0_f64;
        for (i, macro_case) in macro_cases.iter().enumerate() {
            let identity = floats(&macro_case["identity"]);
            let skeleton = floats(&macro_case["skeleton"]);
            let eval = model
                .evaluate_identity_skeleton(&identity, &skeleton)
                .unwrap();
            let base = i * 18439 * 3;
            for (v, p) in eval.vertices_m.iter().enumerate() {
                for k in 0..3 {
                    let got = f64::from([p.x, p.y, p.z][k]);
                    let want = f64::from(expected[base + v * 3 + k]);
                    worst_full = worst_full.max((got - want).abs());
                }
            }
        }
        println!("full 69 x 18,439 vertex reference worst error: {worst_full:.3e} m");
        assert!(worst_full <= VERTEX_ERROR_GATE_M);
    }
}

#[test]
fn release_evaluator_median_under_5ms() {
    if cfg!(debug_assertions) {
        eprintln!("SKIP mhr_static timing gate in debug build (run --release)");
        return;
    }
    let Some((rig, lod)) = local_assets() else {
        eprintln!("SKIP mhr_static timing: local official MHR arrays not provided");
        return;
    };
    let model = MhrStaticModel::load(&rig, &lod).expect("load local official MHR arrays");
    let macro_fixture: Value = serde_json::from_str(MACRO_FIXTURES).unwrap();
    let case = macro_fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "all_max")
        .expect("all_max case");
    let identity = floats(&case["identity"]);
    let skeleton = floats(&case["skeleton"]);

    for _ in 0..5 {
        model
            .evaluate_identity_skeleton(&identity, &skeleton)
            .unwrap();
    }
    let mut times_ms = Vec::with_capacity(30);
    for _ in 0..30 {
        let t = std::time::Instant::now();
        let eval = model
            .evaluate_identity_skeleton(&identity, &skeleton)
            .unwrap();
        std::hint::black_box(&eval.vertices_m);
        times_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times_ms[times_ms.len() / 2];
    let min = times_ms[0];
    let max = times_ms[times_ms.len() - 1];
    println!(
        "Rust MHR static evaluator timing (release, all_max case, 18,439 verts): \
         median {median:.3} ms, min {min:.3} ms, max {max:.3} ms (gate 5 ms)"
    );
    assert!(median <= 5.0, "median {median:.3} ms exceeds the 5 ms gate");
}
