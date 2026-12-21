// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round-33 G3 evidence for the native MHR LOD1 starter.
//!
//! Pins the neutral/pose/expression numbers from the Blender cooker receipt
//! (`docs/persona/mhr-native-starter.md` / `Persona-Native-Starter/receipt.json`)
//! and verifies that the local starter GLB reopens to the canonical vertex
//! position/index digests. Skips when the local `Persona-Native-Starter`
//! checkout is absent (the asset is not committed).

use std::path::Path;

use foreplay_persona::body_controls_base::{
    BodyControlBaseMesh, MHR_STARTER_INDICES_SHA256, MHR_STARTER_POSITION_SHA256,
    MHR_STARTER_TRIANGLE_COUNT, MHR_STARTER_VERTEX_COUNT, locate_local_mhr_starter,
};
use sha2::{Digest, Sha256};

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn g3_native_mhr_lod1_starter_receipt_and_reopen_digests() {
    let Some(starter) = locate_local_mhr_starter() else {
        eprintln!(
            "SKIP G3 MHR LOD1 starter evidence: local Persona-Native-Starter checkout not found"
        );
        return;
    };
    let receipt_path = starter.with_file_name("receipt.json");
    let Some(receipt_bytes) = std::fs::read(&receipt_path).ok() else {
        eprintln!("SKIP G3 MHR LOD1 starter evidence: receipt.json missing beside starter");
        return;
    };
    let receipt: serde_json::Value = serde_json::from_slice(&receipt_bytes).unwrap();

    // Published neutral / pose / expression evidence from the Blender cook.
    assert_eq!(
        receipt["source_archive_sha256"],
        "e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94"
    );
    assert_eq!(receipt["source_vertices"], 18_439);
    assert_eq!(receipt["export_vertices_after_uv_split"], 19_455);
    assert_eq!(receipt["triangles"], 36_874);
    assert_eq!(receipt["joints"], 126);
    assert_eq!(receipt["body_identity_controls"], 20);
    assert_eq!(receipt["head_identity_controls"], 20);
    assert_eq!(receipt["hand_identity_controls"], 5);
    assert_eq!(receipt["expression_controls"], 72);
    assert_eq!(receipt["pose_correctives"], false);

    let almost = |value: &serde_json::Value, expected: f64| {
        let got = value.as_f64().unwrap();
        assert!(
            (got - expected).abs() < 1.0e-15,
            "expected {expected:e}, got {got:e}"
        );
    };
    almost(&receipt["neutral_max_error_metres"], 1.091351123250206e-6);
    almost(&receipt["pose_max_error_metres"], 4.772560714627616e-6);
    almost(
        &receipt["pose_vertex_max_displacement_metres"],
        0.5180603241810637,
    );
    let morph = &receipt["morph_max_displacements_metres"];
    assert_eq!(morph.as_object().unwrap().len(), 3);
    almost(&morph["Body - MHR body 01"], 0.03277501060380816);
    almost(&morph["Face - Blink left"], 0.009633375081306149);
    almost(&morph["Face - Jaw drop"], 0.03970611900132875);

    // Reopen digest: both the raw cooked GLB file and the parsed body mesh
    // must match their canonical SHA-256 constants, before and after a fresh
    // parse of the same bytes.
    assert_eq!(
        sha256_file(&starter),
        "e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&receipt_bytes)),
        "47bb063a611bad085f7c75fa1cef0fd76b7f95317139a2fac9baff3315caceac"
    );
    let bytes = std::fs::read(&starter).unwrap();
    let base = BodyControlBaseMesh::load(&starter).unwrap();
    assert_eq!(base.vertex_count(), MHR_STARTER_VERTEX_COUNT);
    assert_eq!(base.triangle_count(), MHR_STARTER_TRIANGLE_COUNT);
    assert_eq!(base.position_sha256(), MHR_STARTER_POSITION_SHA256);
    assert_eq!(base.indices_sha256(), MHR_STARTER_INDICES_SHA256);
    assert!(base.is_documented_mhr_starter());
    assert_eq!(base.uvs().len(), 19_455);
    assert_eq!(base.normals().len(), 19_455);

    let reopened = BodyControlBaseMesh::from_glb_bytes(&bytes).unwrap();
    assert_eq!(reopened.vertex_count(), MHR_STARTER_VERTEX_COUNT);
    assert_eq!(reopened.triangle_count(), MHR_STARTER_TRIANGLE_COUNT);
    assert_eq!(reopened.position_sha256(), base.position_sha256());
    assert_eq!(reopened.indices_sha256(), base.indices_sha256());
    assert_eq!(reopened.position_sha256(), MHR_STARTER_POSITION_SHA256);
    assert_eq!(reopened.indices_sha256(), MHR_STARTER_INDICES_SHA256);
}
