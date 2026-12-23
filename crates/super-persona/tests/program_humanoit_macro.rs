// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Humanoit macro state through the revisioned SuperPersonaProgram, separate
//! from the 128-control body_controls state.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use foreplay_persona::humanoit_macro::{HumanoitMacroId, HumanoitMacroState};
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
            "persona-program-macro-test-{}-{id}",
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
fn program_humanoit_macro_set_reset_clear_undo_and_save_reload() {
    let mut program = SuperPersonaProgram::new_project("Macro program").unwrap();
    assert_eq!(program.humanoit_macro(), None);
    let state = macro_state(40.0);

    let first = program
        .apply(
            0,
            SuperPersonaCommand::SetHumanoitMacro {
                state: state.clone(),
            },
            "user",
            Some("macro-set"),
        )
        .unwrap();
    assert_eq!(first.previous_revision, 0);
    assert_eq!(first.new_revision, 1);
    assert_eq!(first.changed_components, vec!["humanoit_macro".to_string()]);
    assert!(
        first
            .invalidated_derived
            .contains(&"humanoit_macro".to_string())
    );
    assert_eq!(program.humanoit_macro(), Some(&state));
    assert_eq!(program.body_controls(), None);
    assert_eq!(program.revision(), 1);

    // Idempotent replay by request id returns the same receipt at the old revision.
    let replay = program
        .apply(
            0,
            SuperPersonaCommand::SetHumanoitMacro {
                state: state.clone(),
            },
            "user",
            Some("macro-set"),
        )
        .unwrap();
    assert_eq!(replay, first);
    assert_eq!(program.revision(), 1);

    let stale = program
        .apply(
            0,
            SuperPersonaCommand::SetHumanoitMacro {
                state: macro_state(10.0),
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 0,
            actual: 1
        }
    ));
    assert_eq!(program.humanoit_macro(), Some(&state));

    // body_controls and humanoit_macro remain separate states.
    let body = body_controls(5.0);
    let body_receipt = program
        .apply(
            1,
            SuperPersonaCommand::SetBodyControls {
                controls: body.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    assert_eq!(
        body_receipt.changed_components,
        vec!["body_controls".to_string()]
    );
    assert_eq!(program.body_controls(), Some(&body));
    assert_eq!(program.humanoit_macro(), Some(&state));

    let cleared = program
        .apply(2, SuperPersonaCommand::ClearHumanoitMacro, "user", None)
        .unwrap();
    assert_eq!(
        cleared.changed_components,
        vec!["humanoit_macro".to_string()]
    );
    assert_eq!(program.humanoit_macro(), None);
    assert_eq!(program.body_controls(), Some(&body));

    let undone = program.undo(3).unwrap();
    assert_eq!(undone.new_revision, 4);
    assert_eq!(program.humanoit_macro(), Some(&state));
    assert_eq!(program.body_controls(), Some(&body));

    let reset = program
        .apply(4, SuperPersonaCommand::ResetHumanoitMacro, "user", None)
        .unwrap();
    assert_eq!(reset.new_revision, 5);
    assert_eq!(program.humanoit_macro().unwrap().override_count(), 0);
    assert_eq!(program.body_controls(), Some(&body));

    // Persisted program JSON round-trips the macro snapshot at both levels.
    let dir = Fixture::new().root.join("saved-program");
    program.save(&dir).unwrap();
    let reopened = SuperPersonaProgram::open(&dir).unwrap();
    assert_eq!(reopened, program);
    assert_eq!(reopened.humanoit_macro(), program.humanoit_macro());
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("super-persona.project.json")).unwrap()).unwrap();
    assert_eq!(
        raw["humanoit_macro"]["schema"],
        "foreplay.persona.humanoit-body-macro/1"
    );
}

#[test]
fn program_publishes_humanoit_macro_to_the_document_without_touching_body_controls() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Macro publish").unwrap();
    program
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument {
                document: document.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    let state = macro_state(30.0);
    let body = body_controls(4.0);
    program
        .apply(
            1,
            SuperPersonaCommand::SetBodyControls {
                controls: body.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    program
        .apply(
            2,
            SuperPersonaCommand::SetHumanoitMacro {
                state: state.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    assert_eq!(program.character_document().unwrap().revision(), 0);
    assert_eq!(program.character_document().unwrap().humanoit_macro(), None);

    let receipt = program
        .publish_humanoit_macro_to_character_document(3, "user", Some("macro-publish"))
        .unwrap();
    assert_eq!(receipt.new_revision, 4);
    assert_eq!(receipt.changed_components, vec!["character".to_string()]);
    let published = program.character_document().unwrap().clone();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.humanoit_macro(), Some(&state));
    // Only the macro state became a document field; the program-level body
    // controls snapshot was not copied into the document.
    assert_eq!(published.body_controls(), None);
    assert_eq!(program.body_controls(), Some(&body));
    assert_eq!(program.humanoit_macro(), Some(&state));

    // Undo restores the previous document snapshot (macro absent, revision 0);
    // the program-level macro snapshot itself stays attached.
    let undone = program.undo(4).unwrap();
    assert_eq!(undone.new_revision, 5);
    assert_eq!(program.character_document().unwrap().humanoit_macro(), None);
    assert_eq!(program.character_document().unwrap().revision(), 0);
    assert_eq!(program.humanoit_macro(), Some(&state));
    assert_eq!(program.body_controls(), Some(&body));

    // Publish again, then a repeat publish is accepted as a new program
    // revision but leaves the embedded document unchanged (no changed component).
    let republished = program
        .publish_humanoit_macro_to_character_document(5, "user", Some("macro-publish-again"))
        .unwrap();
    assert_eq!(republished.new_revision, 6);
    assert_eq!(
        republished.changed_components,
        vec!["character".to_string()]
    );
    assert_eq!(program.character_document().unwrap(), &published);
    let repeat = program
        .publish_humanoit_macro_to_character_document(6, "user", Some("macro-publish-2"))
        .unwrap();
    assert_eq!(repeat.new_revision, 7);
    assert!(repeat.changed_components.is_empty());
    assert_eq!(program.character_document().unwrap(), &published);
}

#[test]
fn publish_requires_both_a_document_and_a_macro_state() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Macro publish validation").unwrap();
    let error = program
        .apply(
            0,
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument,
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));

    program
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument { document },
            "user",
            None,
        )
        .unwrap();
    let error = program
        .apply(
            1,
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument,
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.character_document().unwrap().humanoit_macro(), None);
    assert_eq!(program.revision(), 1);
}
