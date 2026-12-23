// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persisted, revisioned Humanoit macro snapshot on CharacterDocument.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use foreplay_persona::humanoit_macro::{HumanoitMacroId, HumanoitMacroState};
use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    document: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "persona-document-macro-test-{}-{id}",
            std::process::id()
        ));
        let project = root.join("project");
        let source = project.join("Assets/Hero GLB.glb");
        let document = project.join("Hero.persona.json");
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .unwrap();
        Self { root, document }
    }

    fn create(&self) -> CharacterDocument {
        let source = self.root.join("project/Assets/Hero GLB.glb");
        CharacterDocument::create(
            &self.document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Hero preview export".into(),
            },
        )
        .unwrap()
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

fn macro_state(frame: f32) -> HumanoitMacroState {
    let mut state = HumanoitMacroState::new();
    state.set(HumanoitMacroId::Frame, frame).unwrap();
    state
}

fn body_controls(height: f32) -> BodyControlState {
    let mut state = BodyControlState::new();
    state.set(BodyControlId::ProportionHeight, height).unwrap();
    state
}

#[test]
fn humanoit_macro_publish_revisions_round_trip_and_validation() {
    let fixture = Fixture::new();
    let original = fixture.create();
    assert_eq!(original.humanoit_macro(), None);
    assert!(original.humanoit_macro_mapping().is_none());
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("humanoit_macro").is_none());

    let first = macro_state(50.0);
    let published =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 0, first.clone()).unwrap();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.humanoit_macro(), Some(&first));
    assert_eq!(published.body_controls(), None);
    assert_eq!(published.controls(), original.controls());
    assert_eq!(
        published.humanoit_macro_mapping(),
        Some(first.mhr_mapping())
    );
    assert_eq!(
        CharacterDocument::publish_humanoit_macro(&fixture.document, 1, first.clone()).unwrap(),
        published
    );
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert_eq!(
        raw["humanoit_macro"]["schema"],
        "foreplay.persona.humanoit-body-macro/1"
    );
    assert_eq!(raw["humanoit_macro"]["values"]["frame"], 50.0);
    assert_eq!(raw["revision"], 1);
    assert!(raw.get("body_controls").is_none());

    let mut second_state = first.clone();
    second_state.set(HumanoitMacroId::Height, 180.0).unwrap();
    second_state.set(HumanoitMacroId::Muscle, 25.0).unwrap();
    let second =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 1, second_state.clone())
            .unwrap();
    assert_eq!(second.revision(), 2);
    assert_eq!(second.humanoit_macro(), Some(&second_state));
    let latest_bytes = fs::read(&fixture.document).unwrap();
    let stale =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 1, first.clone()).unwrap_err();
    assert!(matches!(
        stale,
        CharacterDocumentError::Conflict {
            expected: 1,
            current: 2
        }
    ));
    assert_eq!(fs::read(&fixture.document).unwrap(), latest_bytes);

    // body_controls and humanoit_macro are separate and coexist unchanged.
    let body = body_controls(7.5);
    let both =
        CharacterDocument::publish_body_controls(&fixture.document, 2, body.clone()).unwrap();
    assert_eq!(both.revision(), 3);
    assert_eq!(both.body_controls(), Some(&body));
    assert_eq!(both.humanoit_macro(), Some(&second_state));
    let reopened = CharacterDocument::open(&fixture.document).unwrap();
    assert_eq!(reopened, both);

    // A document written before this field existed still opens with None.
    let mut legacy: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    legacy.as_object_mut().unwrap().remove("humanoit_macro");
    let legacy_path = fixture.document.with_file_name("Legacy.persona.json");
    fs::write(&legacy_path, serde_json::to_vec_pretty(&legacy).unwrap()).unwrap();
    let legacy_open = CharacterDocument::open(&legacy_path).unwrap();
    assert_eq!(legacy_open.humanoit_macro(), None);
    assert_eq!(legacy_open.body_controls(), Some(&body));
    // (the legacy document was copied to the project root; its source path is relative)

    // Out-of-range macro values, unknown controls and a wrong schema are rejected
    // by HumanoitMacroState's own deserialiser before a document can be opened.
    let mut out_of_range: serde_json::Value = serde_json::from_slice(&latest_bytes).unwrap();
    out_of_range["humanoit_macro"]["values"]["frame"] = serde_json::json!(150.0);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&out_of_range).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));
}

#[test]
fn in_memory_humanoit_macro_revision_mirrors_publish_and_preserves_body_controls() {
    let fixture = Fixture::new();
    let original = fixture.create();
    let state = macro_state(-25.0);

    let in_memory = original.with_revised_humanoit_macro(state.clone()).unwrap();
    assert_eq!(in_memory.revision(), 1);
    assert_eq!(in_memory.humanoit_macro(), Some(&state));
    assert_eq!(original.revision(), 0);
    assert_eq!(original.humanoit_macro(), None);
    assert_eq!(
        in_memory
            .with_revised_humanoit_macro(state.clone())
            .unwrap(),
        in_memory
    );
    let published_first =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 0, state.clone()).unwrap();
    assert_eq!(published_first, in_memory);

    let body = body_controls(-4.0);
    let with_both = in_memory.with_revised_body_controls(body.clone()).unwrap();
    assert_eq!(with_both.revision(), 2);
    assert_eq!(with_both.body_controls(), Some(&body));
    assert_eq!(with_both.humanoit_macro(), Some(&state));
    assert_eq!(
        with_both
            .with_revised_humanoit_macro(state.clone())
            .unwrap(),
        with_both
    );
    let published_both =
        CharacterDocument::publish_body_controls(&fixture.document, 1, body.clone()).unwrap();
    assert_eq!(published_both, with_both);

    // A different state bumps the embedded revision; publishing matches.
    let changed = macro_state(80.0);
    let revised = with_both
        .with_revised_humanoit_macro(changed.clone())
        .unwrap();
    assert_eq!(revised.revision(), 3);
    let published =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 2, changed).unwrap();
    assert_eq!(published.revision(), 3);
    assert_eq!(revised, published);
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        published
    );

    let defaulted = original
        .with_revised_humanoit_macro(HumanoitMacroState::default())
        .unwrap();
    assert_eq!(defaulted.revision(), 1);
    assert_eq!(defaulted.humanoit_macro().unwrap().override_count(), 0);
}

#[test]
fn document_evaluates_humanoit_macro_with_a_caller_loaded_mhr_model_when_available() {
    let Some(rig) = std::env::var_os("FOREPLAY_MHR_RIG_NPZ") else {
        eprintln!("SKIP macro evaluation bridge: FOREPLAY_MHR_RIG_NPZ not set");
        return;
    };
    let Some(lod) = std::env::var_os("FOREPLAY_MHR_LOD1_NPZ") else {
        eprintln!("SKIP macro evaluation bridge: FOREPLAY_MHR_LOD1_NPZ not set");
        return;
    };
    let model = foreplay_persona::mhr_static::MhrStaticModel::load(
        std::path::Path::new(&rig),
        std::path::Path::new(&lod),
    )
    .unwrap();

    let fixture = Fixture::new();
    let original = fixture.create();
    assert!(original.evaluate_humanoit_macro(&model).unwrap().is_none());

    let state = macro_state(40.0);
    let published =
        CharacterDocument::publish_humanoit_macro(&fixture.document, 0, state.clone()).unwrap();
    let evaluated = published.evaluate_humanoit_macro(&model).unwrap().unwrap();
    assert_eq!(evaluated.vertex_count(), 18439);
    let direct = model
        .evaluate_mapping(&published.humanoit_macro_mapping().unwrap())
        .unwrap();
    assert_eq!(evaluated.vertices_m, direct.vertices_m);
    // Evaluating a document does not mutate persistence.
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        published
    );
}
