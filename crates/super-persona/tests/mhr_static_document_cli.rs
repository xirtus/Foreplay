// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round-22 CLI/document/native MHR evaluation integration.
//!
//! The test is opportunistic: it needs the local official `rig.npz` and
//! `lod1.npz` (via env `FOREPLAY_MHR_RIG_NPZ` / `FOREPLAY_MHR_LOD1_NPZ`) and
//! skips cleanly without them. It builds a real `CharacterDocument` carrying a
//! persisted `humanoit_macro` snapshot (the `random_0` case from the committed
//! Humanoit macro parity fixture), then runs the `super-persona` CLI.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::MhrStaticModel;
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
const MACRO_FIXTURE: &str =
    include_str!("../../../docs/persona/research/humanoit-macro-parity-fixtures.json");
const STATIC_FIXTURE: &str =
    include_str!("../../../docs/persona/research/mhr-static-parity-fixture.json");

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "persona-mhr-static-cli-test-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        Self { root }
    }

    fn document(&self) -> (PathBuf, CharacterDocument) {
        let source = self.root.join("Assets/Hero GLB.glb");
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .unwrap();
        let document = self.root.join("Hero.persona.json");
        let created = CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Round 22 native macro CLI document".into(),
            },
        )
        .unwrap();
        (document, created)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn glb(json: &[u8]) -> Vec<u8> {
    let json_len = json.len().next_multiple_of(4);
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend((20 + json_len as u32).to_le_bytes());
    bytes.extend((json_len as u32).to_le_bytes());
    bytes.extend(b"JSON");
    bytes.extend(json);
    bytes.resize(20 + json_len, b' ');
    bytes
}

fn random_zero_state() -> HumanoitMacroState {
    let fixture: serde_json::Value = serde_json::from_str(MACRO_FIXTURE).unwrap();
    let order: Vec<String> = fixture["control_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "random_0")
        .unwrap();
    let values = case["values"].as_array().unwrap();
    let mut state = HumanoitMacroState::new();
    for (name, value) in order.iter().zip(values) {
        let id = name.parse().unwrap();
        state.set(id, value.as_f64().unwrap() as f32).unwrap();
    }
    state
}

#[test]
fn cli_evaluates_real_character_document_macro_and_matches_python_fixture() {
    let (Some(rig), Some(lod)) = (
        std::env::var_os("FOREPLAY_MHR_RIG_NPZ"),
        std::env::var_os("FOREPLAY_MHR_LOD1_NPZ"),
    ) else {
        eprintln!(
            "SKIP round-22 MHR static CLI test: FOREPLAY_MHR_RIG_NPZ / FOREPLAY_MHR_LOD1_NPZ not set"
        );
        return;
    };

    let fixture = Fixture::new();
    let (document_path, _created) = fixture.document();
    let state = random_zero_state();
    assert_eq!(state.override_count(), 29);
    let published = CharacterDocument::publish_humanoit_macro(&document_path, 0, state).unwrap();
    assert_eq!(published.revision(), 1);
    assert!(published.humanoit_macro().is_some());

    let obj = fixture.root.join("random_0-lod1.obj");
    let uv_obj = fixture.root.join("random_0-uv-split.obj");
    let output = Command::new(env!("CARGO_BIN_EXE_super-persona"))
        .arg("evaluate-humanoit-macro")
        .arg(&document_path)
        .arg("--rig")
        .arg(&rig)
        .arg("--lod1")
        .arg(&lod)
        .arg("--obj")
        .arg(&obj)
        .arg("--uv-split-obj")
        .arg(&uv_obj)
        .arg("--expect-vertex-sha256")
        .arg("bb3451c05c8baa05d65782eeee1b878ee3795d3acb0148a29063909c073ab3ff")
        .arg("--expect-quantized-sha256")
        .arg("d76979ff4213f8bab4bbd4a2cdde27dae1aff8b501a4660a34980bc4915e56a7")
        .output()
        .expect("run super-persona CLI");
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();

    assert_eq!(report["document_revision"], 1);
    assert_eq!(report["macro_override_count"], 29);
    assert_eq!(report["vertex_count"], 18_439);
    assert_eq!(report["joint_count"], 127);
    assert_eq!(report["triangle_count"], 36_874);
    assert_eq!(
        report["vertex_sha256"],
        "bb3451c05c8baa05d65782eeee1b878ee3795d3acb0148a29063909c073ab3ff"
    );
    assert_eq!(
        report["vertex_quantized_sha256"],
        "d76979ff4213f8bab4bbd4a2cdde27dae1aff8b501a4660a34980bc4915e56a7"
    );
    eprintln!(
        "CLI bbox min/max = {} / {}; quantized_sha={}",
        report["bbox_min_m"], report["bbox_max_m"], report["vertex_quantized_sha256"]
    );
    assert_eq!(report["uv_split_vertex_count"], 19_455);
    assert_eq!(report["uv_split_source_distinct"], 18_439);
    assert_eq!(report["uv_split_extra_copies"], 1_016);
    assert_eq!(report["uv_split_max_copies"], 4);
    assert_eq!(
        report["uv_split_source_map_sha256"],
        "6ee37b41cfcd6c48f1ab9f2a29647b61c43f865e5e168d2d0e1d9c86912461e2"
    );
    eprintln!(
        "uv_split_vertex_sha256 = {}",
        report["uv_split_vertex_sha256"]
    );

    // OBJ preview artifacts: LOD1 order and UV-split GLB order have the same
    // triangle count but 18,439 vs 19,455 vertices.
    let count_prefix = |path: &PathBuf, prefix: &str| {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| line.starts_with(prefix))
            .count()
    };
    assert_eq!(count_prefix(&obj, "v "), 18_439);
    assert_eq!(count_prefix(&obj, "f "), 36_874);
    assert_eq!(count_prefix(&uv_obj, "v "), 19_455);
    assert_eq!(count_prefix(&uv_obj, "f "), 36_874);

    // Python probe comparison: the committed 69-case parity fixture's
    // `random_0` 64 sampled vertices (derived from the official pip/torch MHR
    // runtime) must match the document-derived evaluation.
    let static_fixture: serde_json::Value = serde_json::from_str(STATIC_FIXTURE).unwrap();
    let indices: Vec<usize> = static_fixture["sample_vertex_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let expected = static_fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "random_0")
        .unwrap()["sample_vertices_m"]
        .as_array()
        .unwrap();

    let model =
        MhrStaticModel::load(PathBuf::from(&rig).as_path(), PathBuf::from(&lod).as_path()).unwrap();
    let evaluated = published.evaluate_humanoit_macro(&model).unwrap().unwrap();
    assert_eq!(evaluated.vertices_m.len(), 18_439);
    let mut max_abs = 0.0_f64;
    for (index, want) in indices.iter().zip(expected) {
        let got = evaluated.vertices_m[*index].to_array();
        for i in 0..3 {
            let want = want[i].as_f64().unwrap();
            max_abs = max_abs.max((f64::from(got[i]) - want).abs());
        }
    }
    assert!(
        max_abs <= 1.0e-5,
        "max sampled error vs Python fixture: {max_abs}"
    );
    eprintln!(
        "round-22 CLI: 18439 verts, uv split 19455, max sampled error vs Python fixture {max_abs:.3e} m"
    );

    // Evaluation is non-mutating: the persisted document keeps the same revision.
    assert_eq!(
        CharacterDocument::open(&document_path).unwrap().revision(),
        1
    );
}
