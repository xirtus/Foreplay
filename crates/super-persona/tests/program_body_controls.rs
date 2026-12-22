// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sparse BodyControlState through the revisioned SuperPersonaProgram.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{
    BODY_CONTROLS_SCHEMA, BodyControlError, BodyControlId, BodyControlState,
};
use super_persona::{SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "super-persona-body-test-{}-{label}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn set_body(controls: BodyControlState) -> SuperPersonaCommand {
    SuperPersonaCommand::SetBodyControls { controls }
}

fn height_override(height: f32) -> BodyControlState {
    let mut controls = BodyControlState::new();
    controls
        .set(BodyControlId::ProportionHeight, height)
        .unwrap();
    controls
}

#[test]
fn body_controls_use_program_revisions_idempotency_stale_and_undo() {
    let mut program = SuperPersonaProgram::new_project("Body controls").unwrap();
    assert_eq!(program.body_controls(), None);

    let neutral = BodyControlState::new();
    assert_eq!(neutral.override_count(), 0);
    assert_eq!(neutral.schema(), BODY_CONTROLS_SCHEMA);
    let first = program
        .apply(0, set_body(neutral.clone()), "user", Some("body-neutral"))
        .unwrap();
    assert_eq!(first.previous_revision, 0);
    assert_eq!(first.new_revision, 1);
    assert_eq!(first.changed_components, vec!["body_controls".to_string()]);
    assert_eq!(program.body_controls(), Some(&neutral));
    assert_eq!(program.body_controls().unwrap().override_count(), 0);

    let elevated = height_override(7.5);
    assert_eq!(elevated.value(BodyControlId::ProportionHeight), 7.5);
    assert_eq!(elevated.override_count(), 1);
    let second = program
        .apply(1, set_body(elevated.clone()), "user", Some("body-height"))
        .unwrap();
    assert_eq!(second.previous_revision, 1);
    assert_eq!(second.new_revision, 2);
    assert_eq!(second.changed_components, vec!["body_controls".to_string()]);
    assert_eq!(program.body_controls(), Some(&elevated));
    assert_eq!(
        program
            .body_controls()
            .unwrap()
            .value(BodyControlId::ProportionHeight),
        7.5
    );
    assert_eq!(program.revision(), 2);

    let after_set = program.snapshot().clone();
    let replay = program
        .apply(
            1,
            set_body(elevated.clone()),
            "another actor",
            Some("body-height"),
        )
        .unwrap();
    assert_eq!(replay, second);
    assert_eq!(program.snapshot(), &after_set);
    assert_eq!(program.revision(), 2);

    let stale = program
        .apply(1, set_body(height_override(9.0)), "user", None)
        .unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 1,
            actual: 2
        }
    ));
    assert_eq!(program.snapshot(), &after_set);

    let undo = program.undo(2).unwrap();
    assert_eq!(undo.previous_revision, 2);
    assert_eq!(undo.new_revision, 3);
    assert_eq!(program.revision(), 3);
    assert_eq!(program.body_controls(), Some(&neutral));
    assert_eq!(program.body_controls().unwrap().override_count(), 0);
    assert_eq!(program.history().len(), 3);

    // Reset is an explicit canonical neutral state; clear returns to absence.
    let third = program
        .apply(3, set_body(height_override(4.0)), "user", None)
        .unwrap();
    assert_eq!(third.new_revision, 4);
    let reset = program
        .apply(4, SuperPersonaCommand::ResetBodyControls, "user", None)
        .unwrap();
    assert_eq!(reset.new_revision, 5);
    assert_eq!(program.body_controls(), Some(&BodyControlState::new()));
    let clear = program
        .apply(5, SuperPersonaCommand::ClearBodyControls, "user", None)
        .unwrap();
    assert_eq!(clear.new_revision, 6);
    assert_eq!(program.body_controls(), None);
}

#[test]
fn body_controls_round_trip_through_save_open_and_undo_after_reload() {
    let temp = TempDir::new("roundtrip");
    let out_dir = temp.path.join("out");
    let mut program = SuperPersonaProgram::new_project("Persisted body").unwrap();
    let state = height_override(7.5);
    let receipt = program
        .apply(0, set_body(state.clone()), "user", Some("persist-height"))
        .unwrap();
    let saved_snapshot = program.snapshot().clone();
    let written = program.save(&out_dir).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&written).unwrap()).unwrap();
    assert_eq!(raw["body_controls"]["schema"], BODY_CONTROLS_SCHEMA);
    assert_eq!(raw["body_controls"]["values"]["proportions.height"], 7.5);
    assert_eq!(raw["revision"], 1);

    let mut reopened = SuperPersonaProgram::open(&out_dir).unwrap();
    assert_eq!(reopened.snapshot(), &saved_snapshot);
    assert_eq!(reopened.body_controls(), Some(&state));
    assert_eq!(
        reopened
            .body_controls()
            .unwrap()
            .value(BodyControlId::ProportionHeight),
        7.5
    );

    // Request-id receipt remains idempotent after persistence.
    let replay = reopened
        .apply(
            0,
            set_body(state.clone()),
            "after reload",
            Some("persist-height"),
        )
        .unwrap();
    assert_eq!(replay, receipt);
    assert_eq!(reopened.snapshot(), &saved_snapshot);

    let undo = reopened.undo(1).unwrap();
    assert_eq!(undo.new_revision, 2);
    assert_eq!(reopened.body_controls(), None);
    assert_eq!(reopened.revision(), 2);
}

#[test]
fn invalid_body_controls_are_rejected_without_mutating_state_or_files() {
    // The public BodyControlState API itself rejects invalid input without
    // changing the state (the custom Deserialize applies the same rules).
    let mut controls = BodyControlState::new();
    assert!(matches!(
        controls.set(BodyControlId::ProportionHeight, 99.0),
        Err(BodyControlError::OutOfRange { .. })
    ));
    assert_eq!(controls.override_count(), 0);
    assert_eq!(controls.value(BodyControlId::ProportionHeight), 0.0);

    let temp = TempDir::new("invalid");
    let out_dir = temp.path.join("out");
    let mut program = SuperPersonaProgram::new_project("Invalid body").unwrap();
    program
        .apply(0, set_body(height_override(7.5)), "user", None)
        .unwrap();
    let saved = program.save(&out_dir).unwrap();
    let original = fs::read_to_string(&saved).unwrap();
    let mut invalid: serde_json::Value = serde_json::from_str(&original).unwrap();
    invalid["body_controls"]["values"]["proportions.height"] = serde_json::json!(99.0);
    let invalid_path = temp.path.join("invalid.project.json");
    fs::write(&invalid_path, invalid.to_string()).unwrap();
    let before_bytes = fs::read(&invalid_path).unwrap();
    let error = SuperPersonaProgram::open(&invalid_path).unwrap_err();
    assert!(matches!(error, SuperPersonaError::Json(_)));
    assert_eq!(fs::read(&invalid_path).unwrap(), before_bytes);

    // Invalid control JSON can never be deserialized into BodyControlState;
    // therefore SetBodyControls cannot receive such a value without unsafe
    // construction. Its validate() call still guards the command path.
    let bad_state = serde_json::json!({
        "schema": BODY_CONTROLS_SCHEMA,
        "symmetry": "linked",
        "values": {"proportions.height": 99.0}
    });
    assert!(serde_json::from_value::<BodyControlState>(bad_state).is_err());
}
