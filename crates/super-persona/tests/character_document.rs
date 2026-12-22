// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use foreplay_persona::body_controls::{BodyControlId, BodyControlState, BodyControlSymmetry};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use super_persona::{
    CHARACTER_DOCUMENT_SCHEMA, CharacterDocument, CharacterDocumentError, CharacterSourceOrigin,
    CharacterSourceProvenance,
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    project: PathBuf,
    source: PathBuf,
    document: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "persona-character-test-{}-{id}",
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
        Self {
            root,
            project,
            source,
            document,
        }
    }

    fn provenance(&self) -> CharacterSourceProvenance {
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "Hero preview export".into(),
        }
    }

    fn create(&self) -> CharacterDocument {
        CharacterDocument::create(&self.document, &self.source, self.provenance()).unwrap()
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

fn controls(value: f32) -> BTreeMap<String, f32> {
    BTreeMap::from([
        ("body/preset/build".into(), value),
        ("face/blink_both".into(), 0.25),
    ])
}

fn body_controls(height: f32) -> BodyControlState {
    let mut state = BodyControlState::new();
    state.set(BodyControlId::ProportionHeight, height).unwrap();
    state
}

#[test]
fn publishing_preflights_secondary_motion_bindings_before_pinning_source() {
    let fixture = Fixture::new();
    let mut asset = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{}, {"mesh": 0, "skin": 0}, {}],
        "skins": [{"joints": [0, 2]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{
            "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [0, 0, 0], "max": [1, 1, 0]
        }],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
        "extras": {"foreplay_secondary_motion": {
            "version": 1, "regions": [{
                "id": "glute_left", "anchor_node": 0, "anchor_offset_m": [0, 0, 0],
                "frequency_hz": [5, 5, 5], "damping_ratio": [0.5, 0.5, 0.5],
                "max_offset_m": 0.025, "targets": [{
                    "node": 1, "primitive": 0, "weights": [{"vertex": 0, "weight": 0.5}]
                }]
            }]
        }}
    });
    let write_asset = |asset: &serde_json::Value| {
        let mut bytes = glb(&serde_json::to_vec(asset).unwrap());
        let length = bytes.len() as u32 + 44;
        bytes[8..12].copy_from_slice(&length.to_le_bytes());
        bytes.extend(36_u32.to_le_bytes());
        bytes.extend(b"BIN\0");
        for pos in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bytes.extend(pos.to_le_bytes());
        }
        fs::write(&fixture.source, bytes).unwrap();
    };
    for (selector, valid, invalid, expected) in [
        ("/anchor_node", 0, 2, "anchor 2 is not a joint"),
        (
            "/targets/0/primitive",
            0,
            9,
            "target (1, 9) is not drawable",
        ),
        (
            "/targets/0/weights/0/vertex",
            0,
            3,
            "weights exceed vertex count",
        ),
    ] {
        let pointer = format!("/extras/foreplay_secondary_motion/regions/0{selector}");
        *asset.pointer_mut(&pointer).unwrap() = invalid.into();
        write_asset(&asset);
        let error =
            CharacterDocument::create(&fixture.document, &fixture.source, fixture.provenance())
                .expect_err("the source profile must fail before its revision is created");
        assert!(
            matches!(error, CharacterDocumentError::SecondaryMotion(message) if message.contains(expected))
        );
        assert!(!fixture.document.exists());
        *asset.pointer_mut(&pointer).unwrap() = valid.into();
    }
    write_asset(&asset);
    let document = fixture.create();
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        document
    );
}

#[test]
fn a_relocated_scene_checks_both_authored_groom_files() {
    let fixture = Fixture::new();
    let source = fs::read(&fixture.source).unwrap();
    let digest = Sha256::digest(&source);
    let mut binding = b"PGBIND01".to_vec();
    binding.extend(digest);
    binding.extend([3_u32, 1, 0, 1, 2].into_iter().flat_map(u32::to_le_bytes));
    binding.extend(
        [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let mut curves = b"PGDRAW01".to_vec();
    curves.extend(digest);
    curves.extend(
        [1_u32, 3, 0, 2, 0, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    curves.extend(
        [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // Triangle
            0.2, 0.3, 0.4, // Tint
            0.0, 0.0, 0.0, 0.00003, // Root
            0.0, 0.0, 0.08, 0.00002, // Tip
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes),
    );
    let binding_file = fixture.project.join("Hair.pgbind");
    let curves_file = fixture.project.join("Hair.pgdraw");
    fs::write(&binding_file, &binding).unwrap();
    fs::write(&curves_file, &curves).unwrap();
    CharacterDocument::create_with_authored_groom(
        &fixture.document,
        &fixture.source,
        fixture.provenance(),
        &binding_file,
        &curves_file,
    )
    .unwrap();
    CharacterDocument::publish_controls(&fixture.document, 0, controls(0.2)).unwrap();

    let export = fixture.root.join("export");
    CharacterDocument::copy_history_to(&fixture.document, &export).unwrap();
    let relocated = fixture.root.join("relocated");
    fs::rename(export, &relocated).unwrap();
    let scene = relocated.join("Scene.fscn");
    let check = || CharacterDocument::resolve_scene_reference(&scene, "Character.persona.json", 0);
    let read = || CharacterDocument::read_scene_source(&scene, "Character.persona.json", 0);
    assert_eq!(check().unwrap().0.revision(), 0);
    assert_eq!(read().unwrap().1, source);

    fs::remove_file(relocated.join("Hair.pgbind")).unwrap();
    assert!(check().unwrap_err().to_string().contains("Hair.pgbind"));
    assert!(read().unwrap_err().to_string().contains("Hair.pgbind"));
    fs::write(relocated.join("Hair.pgbind"), &binding).unwrap();
    let mut modified = curves.clone();
    *modified.last_mut().unwrap() ^= 1;
    fs::write(relocated.join("Hair.pgdraw"), &modified).unwrap();
    assert!(check().unwrap_err().to_string().contains("Hair.pgdraw"));
    assert!(read().unwrap_err().to_string().contains("Hair.pgdraw"));
    fs::write(relocated.join("Hair.pgdraw"), &curves).unwrap();
    assert_eq!(read().unwrap().1, source);
    assert_eq!(fs::read(binding_file).unwrap(), binding);
    assert_eq!(fs::read(curves_file).unwrap(), curves);
}

#[test]
fn source_and_committed_controls_reopen_after_relocating_the_project() {
    let fixture = Fixture::new();
    let original = fs::read(&fixture.source).unwrap();
    let document = fixture.create();
    assert_eq!(document.revision(), 0);
    assert_eq!(document.source().relative_path, "Assets/Hero GLB.glb");
    assert_eq!(document.source().provenance, fixture.provenance());
    assert!(matches!(
        CharacterDocument::create(&fixture.document, &fixture.source, fixture.provenance()),
        Err(CharacterDocumentError::Exists)
    ));
    let published =
        CharacterDocument::publish_controls(&fixture.document, 0, controls(-0.4)).unwrap();
    assert_eq!(published.revision(), 1);
    assert_eq!(
        CharacterDocument::publish_controls(&fixture.document, 1, controls(-0.4)).unwrap(),
        published
    );
    let relocated = fixture.root.join("relocated");
    fs::rename(&fixture.project, &relocated).unwrap();
    let document_path = relocated.join("Hero.persona.json");
    let reopened = CharacterDocument::open(&document_path).unwrap();
    assert_eq!(reopened, published);
    assert_eq!(
        fs::read(reopened.verified_source_path(&document_path).unwrap()).unwrap(),
        original
    );
    let scene_path = relocated.join("Scene.fscn");
    let (pinned, source) =
        CharacterDocument::resolve_scene_reference(&scene_path, "Hero.persona.json", 0).unwrap();
    assert_eq!(pinned, document);
    assert_eq!(fs::read(source).unwrap(), original);
    let (latest, _) =
        CharacterDocument::resolve_scene_reference(&scene_path, "Hero.persona.json", 1).unwrap();
    assert_eq!(latest, reopened);
    assert!(
        CharacterDocument::resolve_scene_reference(&scene_path, "../Hero.persona.json", 0).is_err()
    );
    assert!(
        CharacterDocument::resolve_scene_reference(&scene_path, "Hero.persona.json", 2).is_err()
    );
    let copy = fixture.root.join("export");
    let copied = CharacterDocument::copy_history_to(&document_path, &copy).unwrap();
    assert_eq!(CharacterDocument::open(&copied).unwrap(), published);
    let (copied_pin, asset) = CharacterDocument::resolve_scene_reference(
        &copy.join("Scene.fscn"),
        "Character.persona.json",
        0,
    )
    .unwrap();
    assert_eq!(copied_pin, pinned);
    assert_eq!(fs::read(&asset).unwrap(), original);
    let (decoded_pin, verified_bytes) =
        CharacterDocument::read_scene_source(&copy.join("Scene.fscn"), "Character.persona.json", 0)
            .unwrap();
    assert_eq!(decoded_pin, pinned);
    assert_eq!(verified_bytes, original);
    assert!(CharacterDocument::copy_history_to(&document_path, &copy).is_err());
    fs::write(
        asset,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"b"}}"#),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::read_scene_source(&copy.join("Scene.fscn"), "Character.persona.json", 0,),
        Err(CharacterDocumentError::SourceChanged)
    ));
}

#[test]
fn parallel_edits_allow_one_commit_and_return_the_current_revision_to_the_loser() {
    let fixture = Fixture::new();
    fixture.create();
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let edit = |value| {
            start.wait();
            CharacterDocument::publish_controls(&fixture.document, 0, controls(value))
        };
        let left = scope.spawn(move || edit(0.25));
        let right = scope.spawn(move || edit(0.75));
        let results = [left.join().unwrap(), right.join().unwrap()];
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(
                    result,
                    Err(CharacterDocumentError::Conflict {
                        expected: 0,
                        current: 1
                    })
                ))
                .count(),
            1
        );
        assert_eq!(
            CharacterDocument::open(&fixture.document).unwrap(),
            *results
                .iter()
                .find_map(|result| result.as_ref().ok())
                .unwrap()
        );
    });
}

#[test]
fn source_receipt_and_control_validation_fail_without_writing_a_revision() {
    let fixture = Fixture::new();
    fixture.create();
    assert!(matches!(
        CharacterDocument::publish_controls(&fixture.document, 0, controls(f32::NAN)),
        Err(CharacterDocumentError::Control(_))
    ));
    let saved = fs::read(&fixture.document).unwrap();
    let changed = glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"b"}}"#);
    assert_eq!(
        changed.len(),
        fs::metadata(&fixture.source).unwrap().len() as usize
    );
    fs::write(&fixture.source, changed).unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::SourceChanged)
    ));
    assert!(matches!(
        CharacterDocument::publish_controls(&fixture.document, 0, controls(1.0)),
        Err(CharacterDocumentError::SourceChanged)
    ));
    assert_eq!(fs::read(&fixture.document).unwrap(), saved);
}

#[test]
fn rejects_external_resources_and_paths() {
    let fixture = Fixture::new();
    let exported = fixture.root.join("outside.glb");
    fs::copy(&fixture.source, &exported).unwrap();
    assert!(matches!(
        CharacterDocument::create(&fixture.document, &exported, fixture.provenance()),
        Err(CharacterDocumentError::SourcePath)
    ));
    fs::write(
        &fixture.source,
        glb(br#"{"asset":{"version":"2.0"},"images":[{"uri":"skin.png"}]}"#),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::create(&fixture.document, &fixture.source, fixture.provenance()),
        Err(CharacterDocumentError::Glb)
    ));
    fs::copy(&exported, &fixture.source).unwrap();
    fixture.create();
    let contents = fs::read_to_string(&fixture.document)
        .unwrap()
        .replace("Assets/Hero GLB.glb", "../outside.glb");
    fs::write(&fixture.document, contents).unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::SourcePath)
    ));
}

#[test]
fn body_controls_publish_revisions_history_copy_scene_pins_and_relocation() {
    let fixture = Fixture::new();
    let original = fixture.create();
    assert_eq!(original.body_controls(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(
        raw.get("body_controls").is_none(),
        "an absent body state must stay omitted from legacy-shaped documents"
    );
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        original
    );

    let first = body_controls(7.5);
    let published =
        CharacterDocument::publish_body_controls(&fixture.document, 0, first.clone()).unwrap();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.body_controls(), Some(&first));
    assert_eq!(published.controls(), original.controls());
    assert_eq!(
        CharacterDocument::publish_body_controls(&fixture.document, 1, first.clone()).unwrap(),
        published
    );
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert_eq!(
        raw["body_controls"]["schema"],
        "foreplay.persona.body-controls/1"
    );
    assert_eq!(raw["body_controls"]["values"]["proportions.height"], 7.5);
    assert_eq!(raw["revision"], 1);
    assert!(raw.get("controls").is_some());

    let mut independent = first.clone();
    independent
        .set_symmetry(BodyControlSymmetry::Independent)
        .unwrap();
    independent
        .set(BodyControlId::BreastLeftSize, 12.0)
        .unwrap();
    assert_eq!(independent.value(BodyControlId::BreastLeftSize), 12.0);
    assert_eq!(independent.value(BodyControlId::BreastRightSize), 0.0);
    let second =
        CharacterDocument::publish_body_controls(&fixture.document, 1, independent.clone())
            .unwrap();
    assert_eq!(second.revision(), 2);
    assert_eq!(second.body_controls(), Some(&independent));
    let latest_bytes = fs::read(&fixture.document).unwrap();
    let stale =
        CharacterDocument::publish_body_controls(&fixture.document, 1, first.clone()).unwrap_err();
    assert!(matches!(
        stale,
        CharacterDocumentError::Conflict {
            expected: 1,
            current: 2
        }
    ));
    assert_eq!(fs::read(&fixture.document).unwrap(), latest_bytes);

    // Each scene pin resolves to its own revision's body state.
    let scene = fixture.project.join("Scene.fscn");
    let (pinned0, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 0).unwrap();
    assert_eq!(pinned0.body_controls(), None);
    let (pinned1, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(pinned1.body_controls(), Some(&first));
    let (pinned2, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 2).unwrap();
    assert_eq!(pinned2.body_controls(), Some(&independent));
    let (source_doc, bytes) =
        CharacterDocument::read_scene_source(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(source_doc, pinned1);
    assert_eq!(bytes, fs::read(&fixture.source).unwrap());

    // History export carries every revision's body state and reopens after relocation.
    let export = fixture.root.join("export");
    let copied = CharacterDocument::copy_history_to(&fixture.document, &export).unwrap();
    assert_eq!(CharacterDocument::open(&copied).unwrap(), second);
    let relocated = fixture.root.join("relocated");
    fs::rename(&export, &relocated).unwrap();
    let relocated_document = relocated.join("Character.persona.json");
    let reopened = CharacterDocument::open(&relocated_document).unwrap();
    assert_eq!(reopened, second);
    let relocated_scene = relocated.join("Scene.fscn");
    let (copied0, _) =
        CharacterDocument::resolve_scene_reference(&relocated_scene, "Character.persona.json", 0)
            .unwrap();
    assert_eq!(copied0.body_controls(), None);
    let (copied1, _) =
        CharacterDocument::resolve_scene_reference(&relocated_scene, "Character.persona.json", 1)
            .unwrap();
    assert_eq!(copied1.body_controls(), Some(&first));
    let (copied2, _) =
        CharacterDocument::resolve_scene_reference(&relocated_scene, "Character.persona.json", 2)
            .unwrap();
    assert_eq!(copied2, second);

    // A document written before body controls existed still opens, unchanged.
    let mut legacy: serde_json::Value =
        serde_json::from_slice(&fs::read(&relocated_document).unwrap()).unwrap();
    legacy.as_object_mut().unwrap().remove("body_controls");
    fs::write(
        &relocated_document,
        serde_json::to_vec_pretty(&legacy).unwrap(),
    )
    .unwrap();
    let legacy_open = CharacterDocument::open(&relocated_document).unwrap();
    assert_eq!(legacy_open.body_controls(), None);
    assert_eq!(legacy_open.revision(), 2);
    assert_eq!(legacy_open.controls(), second.controls());
}

#[test]
fn body_control_publication_preserves_controls_and_in_memory_revisions_match() {
    let fixture = Fixture::new();
    let original = fixture.create();
    let state = body_controls(-4.0);

    // The in-memory helper mirrors publish_body_controls without touching files.
    let in_memory = original.with_revised_body_controls(state.clone()).unwrap();
    assert_eq!(in_memory.revision(), 1);
    assert_eq!(in_memory.body_controls(), Some(&state));
    assert_eq!(in_memory.controls(), original.controls());
    assert_eq!(original.revision(), 0);
    assert_eq!(original.body_controls(), None);
    assert_eq!(
        in_memory.with_revised_body_controls(state.clone()).unwrap(),
        in_memory
    );
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        original
    );

    // Publishing body state then controls keeps the body state attached.
    let with_body =
        CharacterDocument::publish_body_controls(&fixture.document, 0, state.clone()).unwrap();
    let with_both =
        CharacterDocument::publish_controls(&fixture.document, 1, controls(0.2)).unwrap();
    assert_eq!(with_both.revision(), 2);
    assert_eq!(with_both.controls(), &controls(0.2));
    assert_eq!(with_both.body_controls(), Some(&state));
    assert_eq!(
        with_body.with_revised_controls(controls(0.2)).unwrap(),
        with_both
    );
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        with_both
    );
    let scene = fixture.project.join("Scene.fscn");
    let (pinned1, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(pinned1, with_body);
    assert_eq!(pinned1.controls(), original.controls());
    let (pinned2, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 2).unwrap();
    assert_eq!(pinned2, with_both);
}

#[test]
fn invalid_body_control_state_is_rejected_on_read_without_rewriting_files() {
    let fixture = Fixture::new();
    fixture.create();
    let state = body_controls(7.5);
    CharacterDocument::publish_body_controls(&fixture.document, 0, state.clone()).unwrap();
    CharacterDocument::publish_body_controls(&fixture.document, 1, body_controls(-4.0)).unwrap();
    let valid = fs::read(&fixture.document).unwrap();

    // Out-of-range values are rejected by BodyControlState's own deserialiser.
    let mut out_of_range: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    out_of_range["body_controls"]["values"]["proportions.height"] = serde_json::json!(99.0);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&out_of_range).unwrap(),
    )
    .unwrap();
    let invalid = fs::read(&fixture.document).unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));
    assert_eq!(fs::read(&fixture.document).unwrap(), invalid);

    // A linked state whose bilateral pair differs is invalid too.
    let mut asymmetric: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    asymmetric["body_controls"]["values"]["breast.left.size"] = serde_json::json!(12.0);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&asymmetric).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));

    // Unknown body-control fields/names do not slip through the state schema.
    let mut unknown_field: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    unknown_field["body_controls"]["extra"] = serde_json::json!(true);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&unknown_field).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));
    let mut unknown_control: serde_json::Value = serde_json::from_slice(&valid).unwrap();
    unknown_control["body_controls"]["values"]["body.not_a_control"] = serde_json::json!(1.0);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&unknown_control).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));

    // Restoring the valid snapshot reopens, and a pin to revision 1 reads its
    // own revision file (not the current one) with its body state intact.
    fs::write(&fixture.document, &valid).unwrap();
    assert_eq!(
        CharacterDocument::open(&fixture.document)
            .unwrap()
            .body_controls(),
        Some(&body_controls(-4.0))
    );
    let scene = fixture.project.join("Scene.fscn");
    let (pinned1, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(pinned1.body_controls(), Some(&state));

    // A revision file with invalid body state is rejected by scene resolution.
    let revision_one = fixture
        .project
        .join(".Hero.persona.json.revision-1.persona.json");
    let mut broken: serde_json::Value =
        serde_json::from_slice(&fs::read(&revision_one).unwrap()).unwrap();
    broken["body_controls"]["values"]["proportions.height"] = serde_json::json!(99.0);
    fs::write(&revision_one, serde_json::to_vec_pretty(&broken).unwrap()).unwrap();
    assert!(matches!(
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1),
        Err(CharacterDocumentError::Json(_))
    ));
    let (latest, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 2).unwrap();
    assert_eq!(latest.body_controls(), Some(&body_controls(-4.0)));
}

#[test]
fn character_document_schema_golden_roundtrip_and_unknown_version_rejected() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let bytes = fs::read(&fixture.document).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        value["schema"],
        serde_json::json!("foreplay.persona.character/1")
    );
    assert_eq!(value["schema"].as_str(), Some(CHARACTER_DOCUMENT_SCHEMA));
    assert_eq!(value["revision"], serde_json::json!(0));

    // Canonical JSON of a fresh v1 document is byte-stable and digest-golden.
    let reopened = CharacterDocument::open(&fixture.document).unwrap();
    assert_eq!(reopened, document);
    assert_eq!(serde_json::to_vec_pretty(&reopened).unwrap(), bytes);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "87a29d3ed941e98c6450c177dc6b75d706b7949e7e59502316f8fc85e24021c8"
    );

    // Unknown versions are refused, never silently migrated or rewritten.
    let mut wrong = value.clone();
    for bad in [
        "foreplay.persona.character/0",
        "foreplay.persona.character/2",
        "foreplay.persona.character/999",
    ] {
        wrong["schema"] = serde_json::json!(bad);
        fs::write(
            &fixture.document,
            serde_json::to_vec_pretty(&wrong).unwrap(),
        )
        .unwrap();
        match CharacterDocument::open(&fixture.document).unwrap_err() {
            CharacterDocumentError::Schema(found) => assert_eq!(found, bad),
            other => panic!("expected Schema({bad}), got {other:?}"),
        }
    }
    // The restored v1 bytes still reopen and equal the original document.
    fs::write(&fixture.document, &bytes).unwrap();
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        document
    );

    // An older additive v1 document without later optional fields still
    // opens: compatibility comes from serde defaults, not a version rewrite.
    let mut legacy = value;
    legacy.as_object_mut().unwrap().remove("body_controls");
    legacy.as_object_mut().unwrap().remove("humanoit_macro");
    legacy.as_object_mut().unwrap().remove("authored_groom");
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&legacy).unwrap(),
    )
    .unwrap();
    let legacy_document = CharacterDocument::open(&fixture.document).unwrap();
    assert_eq!(legacy_document.controls(), document.controls());
    assert_eq!(legacy_document.revision(), document.revision());
    assert_eq!(legacy_document.body_controls(), None);
    assert_eq!(legacy_document.humanoit_macro(), None);
}
