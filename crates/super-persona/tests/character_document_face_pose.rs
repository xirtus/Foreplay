// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 24 minimal rig/pose family: typed face-pose presets on the
//! CharacterDocument (with real legacy-rig expression weights) and the
//! revisioned program commands that set/clear them.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use foreplay_persona::face_library::PersonaFacePose;
use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterFacePose, CharacterSourceOrigin,
    CharacterSourceProvenance, SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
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
            "persona-face-pose-test-{}-{id}",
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

    fn create(&self) -> CharacterDocument {
        CharacterDocument::create(
            &self.document,
            &self.source,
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

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

#[test]
fn face_pose_presets_have_real_weights_and_file_roundtrip() {
    // The typed preset is a one-to-one token over the existing legacy-rig face
    // pose presets and returns their real 263-entry expression weights.
    for (typed, persona) in CharacterFacePose::ALL.into_iter().zip(PersonaFacePose::ALL) {
        assert_eq!(typed.to_persona(), persona);
        assert_eq!(typed.label(), persona.label());
        assert_eq!(typed.weights(), persona.weights());
    }
    assert_ne!(
        CharacterFacePose::Smile.weights(),
        CharacterFacePose::Neutral.weights()
    );
    assert!(
        CharacterFacePose::Smile
            .weights()
            .iter()
            .any(|weight| *weight > 0.0)
    );

    let fixture = Fixture::new();
    let document = fixture.create();
    assert_eq!(document.face_pose(), None);
    assert_eq!(document.face_pose_weights(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("face_pose").is_none());

    let published =
        CharacterDocument::publish_face_pose(&fixture.document, 0, Some(CharacterFacePose::Smile))
            .unwrap();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.face_pose(), Some(CharacterFacePose::Smile));
    assert_eq!(
        published.face_pose_weights(),
        Some(CharacterFacePose::Smile.weights())
    );
    assert_eq!(published.controls(), document.controls());
    assert_eq!(published.body_controls(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert_eq!(raw["face_pose"], "smile");
    assert_eq!(
        CharacterDocument::publish_face_pose(&fixture.document, 1, Some(CharacterFacePose::Smile))
            .unwrap(),
        published
    );

    let blink =
        CharacterDocument::publish_face_pose(&fixture.document, 1, Some(CharacterFacePose::Blink))
            .unwrap();
    assert_eq!(blink.revision(), 2);
    assert_eq!(blink.face_pose(), Some(CharacterFacePose::Blink));
    let blink_bytes = fs::read(&fixture.document).unwrap();
    let raw: serde_json::Value = serde_json::from_slice(&blink_bytes).unwrap();
    assert_eq!(raw["face_pose"], "blink");

    // In-memory revision helper is identity for the same preset and bumps for
    // a change without touching the original snapshot.
    let jaw_open = blink
        .with_revised_face_pose(Some(CharacterFacePose::JawOpen))
        .unwrap();
    assert_eq!(jaw_open.revision(), 3);
    assert_eq!(jaw_open.face_pose(), Some(CharacterFacePose::JawOpen));
    assert_eq!(blink.revision(), 2);
    assert_eq!(blink.face_pose(), Some(CharacterFacePose::Blink));
    assert_eq!(
        blink
            .with_revised_face_pose(Some(CharacterFacePose::Blink))
            .unwrap(),
        blink
    );
    let cleared = jaw_open.with_revised_face_pose(None).unwrap();
    assert_eq!(cleared.revision(), 4);
    assert_eq!(cleared.face_pose(), None);

    // Scene pins carry each revision's own pose preset, and copy_history_to
    // preserves them across relocation.
    let scene = fixture.project.join("Scene.fscn");
    let (pinned0, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 0).unwrap();
    assert_eq!(pinned0.face_pose(), None);
    let (pinned1, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(pinned1.face_pose(), Some(CharacterFacePose::Smile));
    let (pinned2, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 2).unwrap();
    assert_eq!(pinned2.face_pose(), Some(CharacterFacePose::Blink));
    let export = fixture.root.join("export");
    let _copied = CharacterDocument::copy_history_to(&fixture.document, &export).unwrap();
    let relocated = fixture.root.join("relocated");
    fs::rename(&export, &relocated).unwrap();
    let copied_scene = relocated.join("Scene.fscn");
    let (copied_smile, _) =
        CharacterDocument::resolve_scene_reference(&copied_scene, "Character.persona.json", 1)
            .unwrap();
    assert_eq!(copied_smile.face_pose(), Some(CharacterFacePose::Smile));
    let copied_document = relocated.join("Character.persona.json");
    assert_eq!(
        CharacterDocument::open(&copied_document)
            .unwrap()
            .face_pose(),
        Some(CharacterFacePose::Blink)
    );

    // `None` clears the field and is idempotent; the field is omitted from JSON.
    let cleared_file = CharacterDocument::publish_face_pose(&fixture.document, 2, None).unwrap();
    assert_eq!(cleared_file.revision(), 3);
    assert_eq!(cleared_file.face_pose(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("face_pose").is_none());
    assert_eq!(
        CharacterDocument::publish_face_pose(&fixture.document, 3, None).unwrap(),
        cleared_file
    );

    // Unknown preset tokens fail deserialization like any other invalid doc.
    let mut invalid: serde_json::Value = serde_json::from_slice(&blink_bytes).unwrap();
    invalid["face_pose"] = serde_json::json!("grin");
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&invalid).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Json(_))
    ));
}

#[test]
fn program_face_pose_commands_roundtrip_undo_redo_and_stay_revisioned() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Face pose").unwrap();

    // Requires an attached document.
    let error = program
        .apply(
            0,
            SuperPersonaCommand::SetCharacterFacePose {
                pose: CharacterFacePose::Smile,
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert!(
        error
            .to_string()
            .contains("no character document is attached")
    );
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    program
        .apply(0, attach(document.clone()), "user", Some("attach"))
        .unwrap();
    let state = {
        let mut body = BodyControlState::new();
        body.set(BodyControlId::ProportionHeight, 4.0).unwrap();
        body
    };
    program
        .apply(
            1,
            SuperPersonaCommand::SetBodyControls {
                controls: state.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    let with_body_digest = program.editable_digest().unwrap();

    let set_receipt = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterFacePose {
                pose: CharacterFacePose::Smile,
            },
            "user",
            Some("smile"),
        )
        .unwrap();
    assert_eq!(set_receipt.new_revision, 3);
    assert_eq!(
        set_receipt.changed_components,
        vec!["character".to_string()]
    );
    assert_eq!(program.character_revision(), Some(1));
    let posed = program.character_document().unwrap().clone();
    assert_eq!(posed.face_pose(), Some(CharacterFacePose::Smile));
    assert_eq!(
        posed.face_pose_weights(),
        Some(CharacterFacePose::Smile.weights())
    );
    assert_eq!(posed.controls(), document.controls());
    assert_eq!(program.body_controls(), Some(&state));
    assert_eq!(program.character_document().unwrap().body_controls(), None);
    let smile_digest = program.editable_digest().unwrap();
    assert_ne!(smile_digest, with_body_digest);

    // Request-id idempotency is the usual program ledger behaviour.
    let after_smile = program.snapshot().clone();
    assert_eq!(
        program
            .apply(
                2,
                SuperPersonaCommand::SetCharacterFacePose {
                    pose: CharacterFacePose::Smile,
                },
                "another actor",
                Some("smile"),
            )
            .unwrap(),
        set_receipt
    );
    assert_eq!(program.snapshot(), &after_smile);

    // Stale expected revision is rejected atomically.
    let stale = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterFacePose {
                pose: CharacterFacePose::Blink,
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 2,
            actual: 3
        }
    ));
    assert_eq!(program.snapshot(), &after_smile);

    let clear_receipt = program
        .apply(3, SuperPersonaCommand::ClearCharacterFacePose, "user", None)
        .unwrap();
    assert_eq!(clear_receipt.new_revision, 4);
    assert_eq!(program.character_revision(), Some(2));
    assert_eq!(program.character_document().unwrap().face_pose(), None);
    let cleared_digest = program.editable_digest().unwrap();
    assert_ne!(cleared_digest, smile_digest);
    assert_ne!(cleared_digest, with_body_digest);

    // Undo restores the document snapshot with the Smile preset (its own
    // revision goes back to 1); redo restores the cleared document.
    let undo_clear = program.undo(4).unwrap();
    assert_eq!(undo_clear.new_revision, 5);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program.character_document().unwrap().face_pose(),
        Some(CharacterFacePose::Smile)
    );
    assert_eq!(program.editable_digest().unwrap(), smile_digest);
    let undo_pose = program.undo(5).unwrap();
    assert_eq!(undo_pose.new_revision, 6);
    assert_eq!(program.character_revision(), Some(0));
    assert_eq!(program.character_document().unwrap().face_pose(), None);
    assert_eq!(program.editable_digest().unwrap(), with_body_digest);

    // Save/reopen keeps the embedded document's face preset and both stacks.
    let saved = program.save(&fixture.root.join("out")).unwrap();
    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert_eq!(reopened.editable_digest().unwrap(), with_body_digest);
    let redo_pose = reopened.redo(6).unwrap();
    assert_eq!(redo_pose.new_revision, 7);
    assert_eq!(
        reopened.character_document().unwrap().face_pose(),
        Some(CharacterFacePose::Smile)
    );
    assert_eq!(reopened.editable_digest().unwrap(), smile_digest);
    let redo_clear = reopened.redo(7).unwrap();
    assert_eq!(redo_clear.new_revision, 8);
    assert_eq!(reopened.character_document().unwrap().face_pose(), None);
    assert_eq!(reopened.editable_digest().unwrap(), cleared_digest);

    // Re-open via undo to a Smile state, save, and check the persisted JSON
    // carries the face_pose token alongside the other document fields.
    reopened.undo(8).unwrap();
    let saved_with_pose = reopened.save(&fixture.root.join("out_pose")).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved_with_pose).unwrap()).unwrap();
    assert_eq!(raw["character_document"]["face_pose"], "smile");
    assert_eq!(raw["character_document"]["revision"], 1);
    assert!(raw["character_document"].get("body_controls").is_none());
    assert_eq!(raw["body_controls"]["values"]["proportions.height"], 4.0);
    let reopened_pose = SuperPersonaProgram::open(&saved_with_pose).unwrap();
    assert_eq!(
        reopened_pose.character_document().unwrap().face_pose(),
        Some(CharacterFacePose::Smile)
    );
}
