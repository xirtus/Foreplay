// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 24: editable content digest (revision-bookkeeping independent) and
//! program-level undo/redo stacks that survive save/reopen.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use sha2::{Digest, Sha256};
use super_persona::{
    SuperPersonaChange, SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "super-persona-round24-{}-{label}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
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

fn title(text: &str) -> SuperPersonaCommand {
    SuperPersonaCommand::SetTitle {
        title: text.to_string(),
    }
}

fn body_controls(height: f32) -> BodyControlState {
    let mut state = BodyControlState::new();
    state.set(BodyControlId::ProportionHeight, height).unwrap();
    state
}

#[test]
fn editable_digest_covers_content_and_excludes_revision_bookkeeping() {
    let mut program = SuperPersonaProgram::new_project("Digest project").unwrap();
    let base_digest = program.editable_digest().unwrap();
    assert_eq!(base_digest.len(), 64);
    assert!(
        base_digest
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    );
    assert_eq!(program.snapshot().editable_digest().unwrap(), base_digest);
    let canonical_base = program.snapshot().canonical_digest().unwrap();

    // Independently reconstruct the contract: compact-JSON SHA-256 of every
    // serialized project field except exactly `revision`, `parent_revision`
    // and `edit_log`.
    let mut content = serde_json::to_value(program.snapshot()).unwrap();
    let object = content.as_object_mut().unwrap();
    let mut removed = Vec::new();
    for key in ["revision", "parent_revision", "edit_log"] {
        removed.push(object.remove(key));
    }
    assert!(removed.iter().all(Option::is_some));
    let expected = format!(
        "{:x}",
        Sha256::digest(serde_json::to_string(&content).unwrap().as_bytes())
    );
    assert_eq!(base_digest, expected);

    // Included content fields change the digest.
    program
        .apply(0, title("Digest project (retitled)"), "user", None)
        .unwrap();
    let retitled_digest = program.editable_digest().unwrap();
    assert_ne!(retitled_digest, base_digest);
    assert_ne!(
        program.snapshot().canonical_digest().unwrap(),
        canonical_base
    );
    program
        .apply(
            1,
            SuperPersonaCommand::SetBodyControls {
                controls: body_controls(7.5),
            },
            "user",
            None,
        )
        .unwrap();
    let bodied_digest = program.editable_digest().unwrap();
    assert_ne!(bodied_digest, retitled_digest);

    // Returning the editable content to its initial value (original title,
    // body controls cleared) restores the original editable digest while
    // revision, parent_revision and the edit log all advanced.
    program
        .apply(2, title("Digest project"), "user", None)
        .unwrap();
    program
        .apply(3, SuperPersonaCommand::ClearBodyControls, "user", None)
        .unwrap();
    let restored = program.editable_digest().unwrap();
    assert_eq!(restored, base_digest);
    assert_eq!(program.revision(), 4);
    assert_eq!(program.history().len(), 4);
    assert_ne!(
        program.snapshot().canonical_digest().unwrap(),
        canonical_base
    );

    // Explicitly mutate the three excluded fields on a snapshot clone: the
    // editable digest is unchanged, the all-fields canonical digest is not.
    let snapshot = program.snapshot().clone();
    let canonical_now = snapshot.canonical_digest().unwrap();
    let mut excluded = snapshot.clone();
    excluded.revision = 9_999;
    excluded.parent_revision = Some(9_998);
    excluded.edit_log.base_revision = 17;
    excluded.edit_log.commands.clear();
    assert_eq!(excluded.editable_digest().unwrap(), base_digest);
    assert_ne!(excluded.canonical_digest().unwrap(), canonical_now);
    assert_ne!(excluded.canonical_digest().unwrap(), canonical_base);

    // Other serialized fields are part of the contract.
    let mutations: [fn(&mut super_persona::SuperPersonaProject); 5] = [
        |project: &mut super_persona::SuperPersonaProject| project.title.push('!'),
        |project: &mut super_persona::SuperPersonaProject| project.project_id.push('!'),
        |project: &mut super_persona::SuperPersonaProject| project.source.package_name.push('!'),
        |project: &mut super_persona::SuperPersonaProject| project.warnings.push("x".into()),
        |project: &mut super_persona::SuperPersonaProject| {
            project.body_controls = Some(BodyControlState::new())
        },
    ];
    for mutate in mutations {
        let mut changed = snapshot.clone();
        mutate(&mut changed);
        assert_ne!(changed.editable_digest().unwrap(), base_digest);
    }

    // The digest is stable across save/reopen.
    let dir = TempDir::new("digest-reopen");
    program.save(&dir.path).unwrap();
    let reopened = SuperPersonaProgram::open(&dir.path).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert_eq!(reopened.editable_digest().unwrap(), base_digest);
}

#[test]
fn undo_then_redo_walks_the_stack_restores_content_and_survives_reopen() {
    let dir = TempDir::new("redo-stack");
    let mut program = SuperPersonaProgram::new_project("Redo stack").unwrap();
    let base_title = program.title().to_string();
    let initial_digest = program.editable_digest().unwrap();
    assert!(!program.can_undo());
    assert!(!program.can_redo());
    assert!(matches!(
        program.undo(0),
        Err(SuperPersonaError::NothingToUndo { revision: 0 })
    ));
    assert!(matches!(
        program.redo(0),
        Err(SuperPersonaError::NothingToRedo { revision: 0 })
    ));
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    let first = program
        .apply(0, title("One"), "user", Some("title-1"))
        .unwrap();
    let digest_one = program.editable_digest().unwrap();
    let state = body_controls(6.0);
    let second = program
        .apply(
            1,
            SuperPersonaCommand::SetBodyControls {
                controls: state.clone(),
            },
            "user",
            Some("body-1"),
        )
        .unwrap();
    let digest_two = program.editable_digest().unwrap();
    let third = program.apply(2, title("Three"), "user", None).unwrap();
    let digest_three = program.editable_digest().unwrap();
    assert_ne!(initial_digest, digest_one);
    assert_ne!(digest_one, digest_two);
    assert_ne!(digest_two, digest_three);
    assert_eq!(
        [first.new_revision, second.new_revision, third.new_revision],
        [1, 2, 3]
    );
    assert!(program.can_undo());
    assert!(!program.can_redo());

    // Undo walks backwards one edit per new revision (no toggle shortcut).
    let undo_three = program.undo(3).unwrap();
    assert_eq!(undo_three.previous_revision, 3);
    assert_eq!(undo_three.new_revision, 4);
    assert_eq!(undo_three.actor, "undo");
    assert_eq!(undo_three.changed_components, vec!["title".to_string()]);
    assert_eq!(program.editable_digest().unwrap(), digest_two);
    assert_eq!(program.title(), "One");
    assert_eq!(
        program.history()[3].change,
        SuperPersonaChange::Undo { undone_revision: 3 }
    );
    let undo_two = program.undo(4).unwrap();
    assert_eq!(undo_two.new_revision, 5);
    assert_eq!(
        undo_two.changed_components,
        vec!["body_controls".to_string()]
    );
    assert_eq!(program.editable_digest().unwrap(), digest_one);
    assert_eq!(program.body_controls(), None);
    let undo_one = program.undo(5).unwrap();
    assert_eq!(undo_one.new_revision, 6);
    assert_eq!(program.editable_digest().unwrap(), initial_digest);
    assert_eq!(program.title(), base_title);
    assert!(!program.can_undo());
    assert!(program.can_redo());
    assert!(matches!(
        program.undo(6),
        Err(SuperPersonaError::NothingToUndo { revision: 6 })
    ));
    assert_eq!(program.revision(), 6);

    // Save at the bottom of the stack; the reopened program can still redo.
    let saved = program.save(&dir.path).unwrap();
    let snapshot_at_bottom = program.snapshot().clone();
    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), &snapshot_at_bottom);
    assert_eq!(reopened.editable_digest().unwrap(), initial_digest);
    assert!(!reopened.can_undo());
    assert!(reopened.can_redo());

    let redo_one = reopened.redo(6).unwrap();
    assert_eq!(redo_one.previous_revision, 6);
    assert_eq!(redo_one.new_revision, 7);
    assert_eq!(redo_one.actor, "redo");
    assert_eq!(redo_one.changed_components, vec!["title".to_string()]);
    assert_eq!(reopened.editable_digest().unwrap(), digest_one);
    assert_eq!(reopened.title(), "One");
    assert_eq!(
        reopened.history()[6].change,
        SuperPersonaChange::Redo { redone_revision: 6 }
    );
    let redo_two = reopened.redo(7).unwrap();
    assert_eq!(redo_two.new_revision, 8);
    assert_eq!(
        redo_two.changed_components,
        vec!["body_controls".to_string()]
    );
    assert_eq!(reopened.editable_digest().unwrap(), digest_two);
    assert_eq!(reopened.body_controls(), Some(&state));
    let redo_three = reopened.redo(8).unwrap();
    assert_eq!(redo_three.new_revision, 9);
    assert_eq!(redo_three.changed_components, vec!["title".to_string()]);
    assert_eq!(reopened.editable_digest().unwrap(), digest_three);
    assert_eq!(reopened.title(), "Three");
    assert!(reopened.can_undo());
    assert!(!reopened.can_redo());
    assert!(matches!(
        reopened.redo(9),
        Err(SuperPersonaError::NothingToRedo { revision: 9 })
    ));
    assert_eq!(reopened.revision(), 9);

    // Wrong expected revisions do not touch the stacks or state.
    let before_stale = reopened.snapshot().clone();
    assert!(matches!(
        reopened.redo(8),
        Err(SuperPersonaError::StaleRevision {
            expected: 8,
            actual: 9
        })
    ));
    assert!(matches!(
        reopened.undo(8),
        Err(SuperPersonaError::StaleRevision {
            expected: 8,
            actual: 9
        })
    ));
    assert_eq!(reopened.snapshot(), &before_stale);

    // A new command after undo clears the redo branch.
    let branch_undo = reopened.undo(9).unwrap();
    assert_eq!(branch_undo.new_revision, 10);
    assert_eq!(reopened.editable_digest().unwrap(), digest_two);
    assert!(reopened.can_redo());
    let branch = reopened.apply(10, title("Branch"), "user", None).unwrap();
    assert_eq!(branch.new_revision, 11);
    let branch_digest = reopened.editable_digest().unwrap();
    assert_ne!(branch_digest, digest_two);
    assert!(!reopened.can_redo());
    assert!(matches!(
        reopened.redo(11),
        Err(SuperPersonaError::NothingToRedo { revision: 11 })
    ));
    assert_eq!(reopened.editable_digest().unwrap(), branch_digest);
    assert_eq!(reopened.revision(), 11);

    // Undo/redo state itself survives another save/reopen cycle.
    let undo_branch = reopened.undo(11).unwrap();
    assert_eq!(undo_branch.new_revision, 12);
    assert_eq!(reopened.editable_digest().unwrap(), digest_two);
    let second_save = reopened.save(&dir.path).unwrap();
    let mut resumed = SuperPersonaProgram::open(&second_save).unwrap();
    assert_eq!(resumed.snapshot(), reopened.snapshot());
    assert!(resumed.can_redo());
    let redo_branch = resumed.redo(12).unwrap();
    assert_eq!(redo_branch.new_revision, 13);
    assert_eq!(resumed.editable_digest().unwrap(), branch_digest);
    assert_eq!(resumed.title(), "Branch");
}

#[test]
fn redo_keeps_revision_cas_and_file_freshness() {
    let dir = TempDir::new("redo-cas");
    let mut program = SuperPersonaProgram::new_project("Redo CAS").unwrap();
    program.apply(0, title("Changed"), "user", None).unwrap();
    program.undo(1).unwrap();
    let saved = program.save(&dir.path).unwrap();
    assert_eq!(program.revision(), 2);

    let mut first = SuperPersonaProgram::open(&saved).unwrap();
    let mut second = SuperPersonaProgram::open(&saved).unwrap();
    let before_second = second.snapshot().clone();

    let first_redo = first.redo(2).unwrap();
    assert_eq!(first_redo.new_revision, 3);
    first.save(&dir.path).unwrap();

    // The second open still believes the file is at revision 2. Its redo is
    // rejected by the same file-freshness CAS as other mutations, untouched.
    let stale = second.redo(2).unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 2,
            actual: 3
        }
    ));
    assert_eq!(second.snapshot(), &before_second);
    assert_eq!(second.revision(), 2);
    let on_disk = SuperPersonaProgram::open(&dir.path).unwrap();
    assert_eq!(on_disk.revision(), 3);
    assert_eq!(on_disk.title(), "Changed");

    // A fresh open at revision 3 rejects an expected-revision mismatch for
    // both undo and redo without mutating anything.
    let mut fresh = SuperPersonaProgram::open(&dir.path).unwrap();
    let before_fresh = fresh.snapshot().clone();
    assert!(matches!(
        fresh.redo(2),
        Err(SuperPersonaError::StaleRevision {
            expected: 2,
            actual: 3
        })
    ));
    assert!(matches!(
        fresh.undo(2),
        Err(SuperPersonaError::StaleRevision {
            expected: 2,
            actual: 3
        })
    ));
    assert_eq!(fresh.snapshot(), &before_fresh);
    // The ledger still holds the undo record, so undo works at revision 3.
    let undo = fresh.undo(3).unwrap();
    assert_eq!(undo.new_revision, 4);
    assert_eq!(fresh.title(), "Redo CAS");
}
