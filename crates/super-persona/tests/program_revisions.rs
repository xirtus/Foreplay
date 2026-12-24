// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Revisioned `SuperPersonaProgram` tests: optimistic concurrency,
//! idempotency, atomic validation, undo and persistence.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use super_persona::{
    SUPER_PERSONA_PROJECT_FILE, SuperPersonaChange, SuperPersonaCommand, SuperPersonaError,
    SuperPersonaProgram, SuperPersonaProject,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "super-persona-program-{}-{}-{}",
        std::process::id(),
        label,
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn title(title: &str) -> SuperPersonaCommand {
    SuperPersonaCommand::SetTitle {
        title: title.to_string(),
    }
}

#[test]
fn project_id_is_deterministic_and_stays_stable_across_revisions() {
    let a = SuperPersonaProgram::new_project("Deterministic Identity").unwrap();
    let b = SuperPersonaProgram::new_project("Deterministic Identity").unwrap();
    assert_eq!(a.project_id(), b.project_id());
    assert!(a.project_id().starts_with("sp_"));
    assert_ne!(
        a.project_id(),
        SuperPersonaProgram::new_project("Different Identity")
            .unwrap()
            .project_id()
    );

    let id = a.project_id().to_string();
    let mut program = a;
    program
        .apply(0, title("Renamed but same identity"), "user", None)
        .unwrap();
    assert_eq!(program.project_id(), id);
}

#[test]
fn stale_revision_is_a_no_op() {
    let mut program = SuperPersonaProgram::new_project("Stale test").unwrap();
    assert_eq!(program.revision(), 0);
    assert_eq!(program.parent_revision(), None);
    assert!(program.history().is_empty());

    let first = program
        .apply(0, title("First title"), "user", None)
        .unwrap();
    assert_eq!(first.previous_revision, 0);
    assert_eq!(first.new_revision, 1);
    assert_eq!(first.changed_components, vec!["title".to_string()]);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.parent_revision(), Some(0));
    assert_eq!(program.title(), "First title");

    let before = program.snapshot().clone();
    let error = program
        .apply(0, title("Must not apply"), "agent", None)
        .unwrap_err();
    assert!(matches!(
        error,
        SuperPersonaError::StaleRevision {
            expected: 0,
            actual: 1
        }
    ));
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.history().len(), 1);

    let error = program.undo(0).unwrap_err();
    assert!(matches!(
        error,
        SuperPersonaError::StaleRevision {
            expected: 0,
            actual: 1
        }
    ));
    assert_eq!(program.snapshot(), &before);
}

#[test]
fn idempotent_retry_returns_the_original_receipt_without_mutation() {
    let mut program = SuperPersonaProgram::new_project("Idempotent test").unwrap();
    let command = title("Repeated title");
    let original = program
        .apply(0, command.clone(), "agent", Some("req-42"))
        .unwrap();
    let state_after_commit = program.snapshot().clone();

    // Retry with the old expected revision (now stale): the request ledger is
    // checked first and returns the original receipt.
    let replay = program
        .apply(0, command.clone(), "agent", Some("req-42"))
        .unwrap();
    assert_eq!(replay, original);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.snapshot(), &state_after_commit);
    assert_eq!(program.history().len(), 1);

    // Retrying with the current expected revision returns the same receipt as
    // well, regardless of a differently labelled retry actor.
    let replay_current = program
        .apply(1, command.clone(), "retrying-agent", Some("req-42"))
        .unwrap();
    assert_eq!(replay_current, original);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.history().len(), 1);

    let error = program
        .apply(1, title("Other command"), "agent", Some("req-42"))
        .unwrap_err();
    assert!(matches!(
        error,
        SuperPersonaError::IdempotencyConflict { .. }
    ));
    assert_eq!(program.snapshot(), &state_after_commit);
    assert_eq!(program.revision(), 1);
}

#[test]
fn invalid_command_is_atomic_and_does_not_consume_request_id() {
    let mut program = SuperPersonaProgram::new_project("Atomic test").unwrap();
    let before = program.snapshot().clone();

    let error = program
        .apply(0, title("   "), "user", Some("invalid-request"))
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    // Atomic rejection did not record the idempotency key or create a revision.
    let receipt = program
        .apply(
            0,
            title("Valid after invalid"),
            "user",
            Some("invalid-request"),
        )
        .unwrap();
    assert_eq!(receipt.previous_revision, 0);
    assert_eq!(receipt.new_revision, 1);
    assert_eq!(program.revision(), 1);
    assert_eq!(program.history().len(), 1);

    let before_second = program.snapshot().clone();
    let error = program
        .apply(1, title(&"x".repeat(201)), "user", None)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before_second);
    assert_eq!(program.revision(), 1);
}

#[test]
fn undo_creates_a_new_revision_equal_to_the_prior_state() {
    let mut program = SuperPersonaProgram::new_project("Undo test").unwrap();
    let revision_zero = program.snapshot().clone();
    let first = program
        .apply(0, title("Changed"), "user", Some("change-1"))
        .unwrap();
    let after_first = program.snapshot().clone();

    let error = program.undo(0).unwrap_err();
    assert!(matches!(
        error,
        SuperPersonaError::StaleRevision {
            expected: 0,
            actual: 1
        }
    ));
    assert_eq!(program.snapshot(), &after_first);

    let history_before = program.history().to_vec();
    let undo_receipt = program.undo(1).unwrap();
    assert_eq!(undo_receipt.previous_revision, 1);
    assert_eq!(undo_receipt.new_revision, 2);
    assert_eq!(undo_receipt.changed_components, vec!["title".to_string()]);
    assert_eq!(program.revision(), 2);
    assert_eq!(program.parent_revision(), Some(1));
    assert_eq!(program.title(), revision_zero.title);
    assert_eq!(program.history()[..history_before.len()], history_before);
    assert_eq!(program.history().len(), 2);
    assert_eq!(program.history()[1].revision, 2);
    assert_eq!(program.history()[1].parent_revision, Some(1));
    assert!(matches!(
        program.history()[1].change,
        SuperPersonaChange::Undo { undone_revision: 1 }
    ));
    assert_eq!(program.history()[1].before.title, after_first.title);
    assert_eq!(program.snapshot().title, revision_zero.title);
    assert_eq!(program.snapshot().look, revision_zero.look);
    assert_eq!(first.new_revision, 1);

    // An undo at the initial revision is an explicit no-op error.
    let mut fresh = SuperPersonaProgram::new_project("Nothing to undo").unwrap();
    let error = fresh.undo(0).unwrap_err();
    assert!(matches!(
        error,
        SuperPersonaError::NothingToUndo { revision: 0 }
    ));
    assert_eq!(fresh.revision(), 0);
    assert!(fresh.history().is_empty());
}

#[test]
fn save_and_open_round_trip_keeps_id_revision_and_ledger() {
    let mut program = SuperPersonaProgram::new_project("Persistence test").unwrap();
    let id = program.project_id().to_string();
    let receipt_one = program
        .apply(0, title("Saved revision one"), "user", Some("persist-1"))
        .unwrap();
    let receipt_two = program
        .apply(1, title("Saved revision two"), "agent", Some("persist-2"))
        .unwrap();
    let expected = program.snapshot().clone();
    let out_dir = temp_dir("roundtrip");
    let written = program.save(&out_dir).unwrap();
    assert_eq!(written.file_name().unwrap(), SUPER_PERSONA_PROJECT_FILE);

    let raw_json = std::fs::read_to_string(&written).unwrap();
    let value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(value["project_id"], id);
    assert_eq!(value["revision"], 2);
    assert_eq!(value["parent_revision"], 1);
    assert_eq!(value["title"], "Saved revision two");
    assert_eq!(value["edit_log"]["commands"].as_array().unwrap().len(), 2);
    assert!(value["edit_log"]["commands"][0]["receipt"].is_object());

    let mut reopened = SuperPersonaProgram::open(&out_dir).unwrap();
    assert_eq!(reopened.snapshot(), &expected);
    assert_eq!(reopened.project_id(), id);
    assert_eq!(reopened.revision(), 2);
    assert_eq!(reopened.parent_revision(), Some(1));
    assert_eq!(reopened.history().len(), 2);
    assert_eq!(
        reopened.history()[0].request_id.as_deref(),
        Some("persist-1")
    );
    assert_eq!(
        reopened.history()[1].request_id.as_deref(),
        Some("persist-2")
    );

    // The persisted ledger still supports idempotent retry.
    let replay = reopened
        .apply(0, title("Saved revision one"), "user", Some("persist-1"))
        .unwrap();
    assert_eq!(replay, receipt_one);
    assert_eq!(reopened.snapshot(), &expected);
    assert_eq!(reopened.revision(), 2);
    assert_eq!(receipt_two.new_revision, 2);

    // Open through an explicit JSON filename too.
    let explicit = out_dir.join("alternate.project.json");
    program.save(&explicit).unwrap();
    let via_file = SuperPersonaProgram::open(&explicit).unwrap();
    assert_eq!(via_file.snapshot(), &expected);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn pre_revision_json_defaults_are_backward_compatible() {
    let program = SuperPersonaProgram::new_project("Legacy input").unwrap();
    let expected_id = program.project_id().to_string();
    let mut value = serde_json::to_value(program.snapshot()).unwrap();
    let object = value.as_object_mut().unwrap();
    object.remove("project_id");
    object.remove("revision");
    object.remove("parent_revision");
    object.remove("title");
    object.remove("edit_log");

    let project = SuperPersonaProject::from_json_str(&value.to_string()).unwrap();
    assert_eq!(project.project_id, expected_id);
    assert_eq!(project.revision, 0);
    assert_eq!(project.parent_revision, None);
    assert_eq!(project.title, "Legacy input");
    assert!(project.edit_log.commands.is_empty());

    let wrapped = SuperPersonaProgram::from_project(project).unwrap();
    assert_eq!(wrapped.revision(), 0);
    assert!(wrapped.history().is_empty());
}

#[test]
fn replace_look_validates_then_undo_restores_it_if_fixture_present() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let look_path = root.join("port_mounts/persona-mc-tina-look.json");
    let Ok(look_json) = std::fs::read_to_string(&look_path) else {
        eprintln!(
            "skipping ReplaceLook test: {} is absent",
            look_path.display()
        );
        return;
    };
    let look = MhpkgLookSpec::from_json_str(&look_json).unwrap();
    let mut edited = look.clone();
    edited.asset.name.push_str("_edited");

    let mut program = SuperPersonaProgram::new_project("Look test").unwrap();
    let original_snapshot = program.snapshot().clone();
    assert!(program.look().is_none());
    let receipt = program
        .apply(
            0,
            SuperPersonaCommand::ReplaceLook {
                look: edited.clone(),
            },
            "lookdev",
            Some("look-1"),
        )
        .unwrap();
    assert_eq!(receipt.changed_components, vec!["look".to_string()]);
    assert!(receipt.invalidated_derived.contains(&"look".to_string()));
    assert_eq!(program.look(), Some(&edited));
    assert_eq!(program.title(), original_snapshot.title);

    let mut invalid = edited.clone();
    invalid.schema = "foreplay.mhpkg-look/999".to_string();
    let before_invalid = program.snapshot().clone();
    let error = program
        .apply(
            1,
            SuperPersonaCommand::ReplaceLook { look: invalid },
            "lookdev",
            None,
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before_invalid);
    assert_eq!(program.revision(), 1);

    let undo = program.undo(1).unwrap();
    assert_eq!(undo.new_revision, 2);
    assert_eq!(program.look(), original_snapshot.look.as_ref());
    assert_eq!(program.title(), original_snapshot.title);
    assert_eq!(program.revision(), 2);
    assert_eq!(program.history().len(), 2);
}
