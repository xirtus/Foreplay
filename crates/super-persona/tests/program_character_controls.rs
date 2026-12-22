// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! CharacterDocument controls through the revisioned SuperPersonaProgram.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
    SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    source: PathBuf,
    document: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "persona-program-character-test-{}-{id}",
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

fn controls(value: f32) -> BTreeMap<String, f32> {
    BTreeMap::from([
        ("body/preset/build".into(), value),
        ("face/blink_both".into(), 0.25),
    ])
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

fn set_controls(controls: BTreeMap<String, f32>) -> SuperPersonaCommand {
    SuperPersonaCommand::SetCharacterControls { controls }
}

#[test]
fn character_controls_use_program_revisions_idempotency_and_undo() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Character controls").unwrap();

    let attach_receipt = program
        .apply(0, attach(document.clone()), "user", Some("attach-1"))
        .unwrap();
    assert_eq!(attach_receipt.previous_revision, 0);
    assert_eq!(attach_receipt.new_revision, 1);
    assert_eq!(
        attach_receipt.changed_components,
        vec!["character".to_string()]
    );
    assert_eq!(program.character_document(), Some(&document));
    assert_eq!(program.character_controls(), Some(document.controls()));
    assert_eq!(program.character_revision(), Some(0));

    let desired = controls(-0.4);
    let set_receipt = program
        .apply(
            1,
            set_controls(desired.clone()),
            "user",
            Some("set-controls-1"),
        )
        .unwrap();
    assert_eq!(set_receipt.previous_revision, 1);
    assert_eq!(set_receipt.new_revision, 2);
    assert_eq!(
        set_receipt.changed_components,
        vec!["character".to_string()]
    );
    assert_eq!(program.character_controls(), Some(&desired));
    assert_eq!(program.character_revision(), Some(1));

    let after_set = program.snapshot().clone();
    let replay = program
        .apply(
            1,
            set_controls(desired.clone()),
            "another actor",
            Some("set-controls-1"),
        )
        .unwrap();
    assert_eq!(replay, set_receipt);
    assert_eq!(program.snapshot(), &after_set);
    assert_eq!(program.revision(), 2);

    let stale_error = program
        .apply(1, set_controls(controls(0.9)), "user", None)
        .unwrap_err();
    assert!(matches!(
        stale_error,
        SuperPersonaError::StaleRevision {
            expected: 1,
            actual: 2
        }
    ));
    assert_eq!(program.snapshot(), &after_set);

    let undo_receipt = program.undo(2).unwrap();
    assert_eq!(undo_receipt.previous_revision, 2);
    assert_eq!(undo_receipt.new_revision, 3);
    assert_eq!(program.revision(), 3);
    assert_eq!(program.parent_revision(), Some(2));
    assert_eq!(program.character_document(), Some(&document));
    assert_eq!(program.character_controls(), Some(document.controls()));
    assert_eq!(program.character_revision(), Some(0));
    assert_eq!(program.history().len(), 3);
    assert_eq!(
        program.history()[2].before.character_document.as_ref(),
        Some(&after_set.character_document.clone().unwrap())
    );
}

#[test]
fn character_controls_round_trip_through_save_open_and_undo_after_reload() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Persisted controls").unwrap();
    program
        .apply(0, attach(document.clone()), "user", Some("attach-persist"))
        .unwrap();
    let desired = controls(0.6);
    let set_receipt = program
        .apply(
            1,
            set_controls(desired.clone()),
            "user",
            Some("controls-persist"),
        )
        .unwrap();
    let saved_snapshot = program.snapshot().clone();
    let out_dir = fixture.root.join("program_out");
    let written = program.save(&out_dir).unwrap();
    assert_eq!(written.file_name().unwrap(), "super-persona.project.json");

    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&written).unwrap()).unwrap();
    assert_eq!(raw["revision"], 2);
    assert_eq!(
        raw["character_document"]["controls"]["body/preset/build"],
        0.6
    );
    assert_eq!(
        raw["character_document"]["controls"]["face/blink_both"],
        0.25
    );
    assert_eq!(raw["character_document"]["revision"], 1);

    let mut reopened = SuperPersonaProgram::open(&out_dir).unwrap();
    assert_eq!(reopened.snapshot(), &saved_snapshot);
    assert_eq!(reopened.character_controls(), Some(&desired));
    assert_eq!(reopened.character_revision(), Some(1));

    // The persisted edit-log receipt still makes the retry idempotent.
    let replay = reopened
        .apply(
            1,
            set_controls(desired.clone()),
            "after reload",
            Some("controls-persist"),
        )
        .unwrap();
    assert_eq!(replay, set_receipt);
    assert_eq!(reopened.snapshot(), &saved_snapshot);

    let undo = reopened.undo(2).unwrap();
    assert_eq!(undo.new_revision, 3);
    assert_eq!(reopened.character_controls(), Some(document.controls()));
    assert_eq!(reopened.character_revision(), Some(0));
    assert_eq!(reopened.character_document(), Some(&document));
}

#[test]
fn invalid_character_controls_and_invalid_attachment_are_atomic() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Atomic character").unwrap();
    program
        .apply(0, attach(document.clone()), "user", None)
        .unwrap();
    let before = program.snapshot().clone();

    let invalid = BTreeMap::from([("invalid control name".to_string(), 0.5_f32)]);
    let error = program
        .apply(
            1,
            set_controls(invalid.clone()),
            "user",
            Some("invalid-controls"),
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.history().len(), 1);

    // Rejected validation did not consume the request id.
    program
        .apply(
            1,
            set_controls(controls(0.3)),
            "user",
            Some("invalid-controls"),
        )
        .unwrap();
    assert_eq!(program.character_revision(), Some(1));

    // A CharacterDocument deserialized with an invalid control map is also
    // rejected by AttachCharacterDocument before any state changes.
    let mut value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&fixture.document).unwrap()).unwrap();
    value["controls"]["bad"] = serde_json::json!(0.5);
    let invalid_document: CharacterDocument = serde_json::from_value(value).unwrap();
    let before_attach = program.snapshot().clone();
    let error = program
        .apply(program.revision(), attach(invalid_document), "user", None)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before_attach);

    // SetCharacterControls is also an explicit validation error without a doc.
    let mut empty = SuperPersonaProgram::new_project("No character").unwrap();
    let error = empty
        .apply(0, set_controls(controls(0.2)), "user", None)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(empty.revision(), 0);
    assert!(empty.history().is_empty());
}

#[test]
fn character_document_revised_controls_are_in_memory_and_validated() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let saved_bytes = fs::read(&fixture.document).unwrap();

    let desired = controls(-0.4);
    let revised = document.with_revised_controls(desired.clone()).unwrap();
    assert_eq!(revised.revision(), 1);
    assert_eq!(revised.controls(), &desired);
    assert_eq!(revised.source(), document.source());
    assert_eq!(document.revision(), 0);
    assert!(document.controls().is_empty());
    assert_eq!(fs::read(&fixture.document).unwrap(), saved_bytes);
    assert_eq!(
        revised.with_revised_controls(desired).unwrap(),
        revised,
        "an identical in-memory edit is idempotent"
    );

    let invalid = BTreeMap::from([("bad".to_string(), 0.5_f32)]);
    assert!(matches!(
        document.with_revised_controls(invalid),
        Err(CharacterDocumentError::Control(_))
    ));
    assert_eq!(document.revision(), 0);
}
