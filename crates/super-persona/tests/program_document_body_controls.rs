// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Publishing the program-level `body_controls` snapshot into the attached
//! `CharacterDocument` through the revisioned command ledger.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{BodyControlId, BodyControlState, BodyControlSymmetry};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, SuperPersonaCommand,
    SuperPersonaError, SuperPersonaProgram,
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
            "persona-program-document-body-test-{}-{id}",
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

fn body_controls(height: f32) -> BodyControlState {
    let mut state = BodyControlState::new();
    state.set(BodyControlId::ProportionHeight, height).unwrap();
    state
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

fn set_body(controls: BodyControlState) -> SuperPersonaCommand {
    SuperPersonaCommand::SetBodyControls { controls }
}

#[test]
fn publishing_requires_an_attached_document_and_body_controls() {
    let fixture = Fixture::new();
    let document = fixture.create();

    // No document at all.
    let mut program = SuperPersonaProgram::new_project("No document").unwrap();
    let error = program
        .apply(
            0,
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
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

    // Body controls exist, but there is no document to publish them into.
    let mut body_only = SuperPersonaProgram::new_project("Body only").unwrap();
    body_only
        .apply(0, set_body(body_controls(7.5)), "user", None)
        .unwrap();
    let before = body_only.snapshot().clone();
    let error = body_only
        .publish_body_controls_to_character_document(1, "user", Some("publish-no-doc"))
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert!(
        error
            .to_string()
            .contains("no character document is attached")
    );
    assert_eq!(body_only.snapshot(), &before);
    assert_eq!(body_only.revision(), 1);
    assert_eq!(body_only.history().len(), 1);

    // Document exists, but no program-level body-control snapshot is attached.
    let mut document_only = SuperPersonaProgram::new_project("Document only").unwrap();
    document_only
        .apply(0, attach(document.clone()), "user", None)
        .unwrap();
    let before = document_only.snapshot().clone();
    let error = document_only
        .apply(
            1,
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
            "user",
            Some("publish-no-body"),
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert!(error.to_string().contains("no body controls are attached"));
    assert_eq!(document_only.snapshot(), &before);
    assert_eq!(document_only.revision(), 1);
    assert_eq!(document_only.history().len(), 1);
    assert_eq!(document_only.character_revision(), Some(0));
    assert_eq!(
        document_only.character_document().unwrap().body_controls(),
        None
    );

    // Rejected validation does not consume the request id.
    document_only
        .apply(1, set_body(body_controls(7.5)), "user", None)
        .unwrap();
    let receipt = document_only
        .apply(
            2,
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
            "user",
            Some("publish-no-body"),
        )
        .unwrap();
    assert_eq!(receipt.new_revision, 3);
    assert_eq!(document_only.character_revision(), Some(1));
    assert_eq!(
        document_only.character_document().unwrap().body_controls(),
        Some(&body_controls(7.5))
    );
}

#[test]
fn publish_copies_program_body_controls_into_the_attached_document() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Publish body").unwrap();
    program
        .apply(0, attach(document.clone()), "user", Some("attach"))
        .unwrap();
    let state1 = body_controls(7.5);
    program
        .apply(1, set_body(state1.clone()), "user", Some("body-1"))
        .unwrap();
    let receipt = program
        .publish_body_controls_to_character_document(2, "publisher", Some("publish-1"))
        .unwrap();
    assert_eq!(receipt.previous_revision, 2);
    assert_eq!(receipt.new_revision, 3);
    assert_eq!(receipt.actor, "publisher");
    assert_eq!(receipt.changed_components, vec!["character".to_string()]);
    assert_eq!(receipt.invalidated_derived, vec!["character".to_string()]);
    assert_eq!(program.revision(), 3);
    assert_eq!(program.body_controls(), Some(&state1));
    let published = program.character_document().unwrap().clone();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.body_controls(), Some(&state1));
    assert_eq!(
        published
            .body_controls()
            .unwrap()
            .value(BodyControlId::ProportionHeight),
        7.5
    );
    assert_eq!(published.controls(), document.controls());
    assert_eq!(published.source(), document.source());

    // The command only updates the embedded snapshot; it never touches files.
    assert_eq!(
        CharacterDocument::open(&fixture.document).unwrap(),
        document
    );

    // Same request id + same command replays the original receipt without a
    // new program revision or document change.
    let after_publish = program.snapshot().clone();
    let replay = program
        .publish_body_controls_to_character_document(2, "another actor", Some("publish-1"))
        .unwrap();
    assert_eq!(replay, receipt);
    assert_eq!(program.snapshot(), &after_publish);
    assert_eq!(program.revision(), 3);

    // Stale expected revision is rejected atomically.
    let stale = program
        .publish_body_controls_to_character_document(2, "user", None)
        .unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 2,
            actual: 3
        }
    ));
    assert_eq!(program.snapshot(), &after_publish);

    // Re-publishing identical content through a new request is an accepted
    // program revision with no changed components and no document bump.
    let no_op = program
        .publish_body_controls_to_character_document(3, "user", Some("publish-2"))
        .unwrap();
    assert_eq!(no_op.previous_revision, 3);
    assert_eq!(no_op.new_revision, 4);
    assert!(no_op.changed_components.is_empty());
    assert!(no_op.invalidated_derived.is_empty());
    assert_eq!(program.revision(), 4);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(program.character_document(), Some(&published));

    // Changing program body controls and publishing again advances the
    // document's own revision and replaces its body state.
    let state2 = body_controls(-4.0);
    program
        .apply(4, set_body(state2.clone()), "user", None)
        .unwrap();
    let receipt2 = program
        .publish_body_controls_to_character_document(5, "user", None)
        .unwrap();
    assert_eq!(receipt2.new_revision, 6);
    assert_eq!(receipt2.changed_components, vec!["character".to_string()]);
    let latest = program.character_document().unwrap();
    assert_eq!(latest.revision(), 2);
    assert_eq!(latest.body_controls(), Some(&state2));
    assert_eq!(program.revision(), 6);
    // History still remembers the document state from before the second publish.
    let prior = program.history()[5]
        .before
        .character_document
        .as_ref()
        .unwrap();
    assert_eq!(prior.revision(), 1);
    assert_eq!(prior.body_controls(), Some(&state1));
}

#[test]
fn published_body_controls_round_trip_save_reload_and_undo() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Persisted body doc").unwrap();
    program
        .apply(0, attach(document.clone()), "user", Some("attach-persist"))
        .unwrap();
    let state = body_controls(7.5);
    program
        .apply(1, set_body(state.clone()), "user", Some("body-persist"))
        .unwrap();
    let publish_receipt = program
        .publish_body_controls_to_character_document(2, "publisher", Some("publish-persist"))
        .unwrap();
    assert_eq!(publish_receipt.new_revision, 3);
    let saved_snapshot = program.snapshot().clone();

    let out_dir = fixture.root.join("program_out");
    let written = program.save(&out_dir).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&written).unwrap()).unwrap();
    assert_eq!(raw["revision"], 3);
    assert_eq!(raw["body_controls"]["values"]["proportions.height"], 7.5);
    assert_eq!(raw["character_document"]["revision"], 1);
    assert_eq!(
        raw["character_document"]["body_controls"]["schema"],
        "foreplay.persona.body-controls/1"
    );
    assert_eq!(
        raw["character_document"]["body_controls"]["values"]["proportions.height"],
        7.5
    );

    let mut reopened = SuperPersonaProgram::open(&out_dir).unwrap();
    assert_eq!(reopened.snapshot(), &saved_snapshot);
    assert_eq!(reopened.revision(), 3);
    assert_eq!(reopened.body_controls(), Some(&state));
    let reopened_document = reopened.character_document().unwrap();
    assert_eq!(reopened_document.revision(), 1);
    assert_eq!(reopened_document.body_controls(), Some(&state));
    assert_eq!(reopened_document.controls(), document.controls());

    // Request-id replay survives the save/reload boundary.
    let replay = reopened
        .publish_body_controls_to_character_document(2, "after reload", Some("publish-persist"))
        .unwrap();
    assert_eq!(replay, publish_receipt);
    assert_eq!(reopened.snapshot(), &saved_snapshot);
    assert_eq!(reopened.revision(), 3);

    // Undo restores the previous embedded CharacterDocument (revision 0 and
    // no body state) while leaving the program-level body snapshot attached.
    let undo = reopened.undo(3).unwrap();
    assert_eq!(undo.previous_revision, 3);
    assert_eq!(undo.new_revision, 4);
    assert_eq!(reopened.revision(), 4);
    assert_eq!(reopened.body_controls(), Some(&state));
    let restored = reopened.character_document().unwrap();
    assert_eq!(restored.revision(), 0);
    assert_eq!(restored.body_controls(), None);
    assert_eq!(restored, &document);
    assert_eq!(reopened.character_controls(), Some(document.controls()));

    // Undo state itself round-trips through save/open.
    let undo_snapshot = reopened.snapshot().clone();
    let reopened_after_undo = SuperPersonaProgram::open(&out_dir).unwrap();
    assert_eq!(reopened_after_undo.snapshot(), &saved_snapshot);
    let undo_dir = fixture.root.join("program_undo_out");
    reopened.save(&undo_dir).unwrap();
    assert_eq!(
        SuperPersonaProgram::open(&undo_dir).unwrap().snapshot(),
        &undo_snapshot
    );

    // The program body snapshot is still publishable after undo (document
    // revision restarts from 0 and advances to 1 again).
    let republished = reopened
        .publish_body_controls_to_character_document(4, "user", None)
        .unwrap();
    assert_eq!(republished.new_revision, 5);
    let document_after = reopened.character_document().unwrap();
    assert_eq!(document_after.revision(), 1);
    assert_eq!(document_after.body_controls(), Some(&state));

    // Independent/asymmetric state also round-trips through the program.
    let mut independent = BodyControlState::new();
    independent
        .set_symmetry(BodyControlSymmetry::Independent)
        .unwrap();
    independent
        .set(BodyControlId::BreastLeftSize, 12.0)
        .unwrap();
    reopened
        .apply(5, set_body(independent.clone()), "user", None)
        .unwrap();
    reopened
        .publish_body_controls_to_character_document(6, "user", None)
        .unwrap();
    let final_document = reopened.character_document().unwrap();
    assert_eq!(final_document.revision(), 2);
    assert_eq!(final_document.body_controls(), Some(&independent));
    reopened.save(&undo_dir).unwrap();
    assert_eq!(
        SuperPersonaProgram::open(&undo_dir)
            .unwrap()
            .character_document()
            .unwrap()
            .body_controls(),
        Some(&independent)
    );
}
