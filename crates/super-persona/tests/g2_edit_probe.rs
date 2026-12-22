// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round-21/22/23 G2 probes, with the round-24 editable digest/redo update:
//! undo restores the editable digest while the all-fields canonical digest
//! still advances with revision bookkeeping.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use foreplay_persona::mhpkg::MhpkgInspection;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use foreplay_persona::provider_jobs::{
    CostEstimate, Operation, Provider, ProviderJobLedger, ProviderJobState, ProviderRequest,
};
use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, RedistributionClass, RightsLedger, RightsPolicy, RightsRecord,
    SuperPersonaCommand, SuperPersonaError, SuperPersonaIdentitySculpt, SuperPersonaProgram,
    SuperPersonaProject,
};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "super-persona-g2-{}-{}-{}",
        std::process::id(),
        label,
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn title(text: &str) -> SuperPersonaCommand {
    SuperPersonaCommand::SetTitle {
        title: text.to_string(),
    }
}

fn saved_new_project(label: &str) -> (PathBuf, PathBuf) {
    let dir = temp_dir(label);
    let program = SuperPersonaProgram::new_project(label).unwrap();
    let path = program.save(&dir).unwrap();
    (dir, path)
}

#[test]
fn undo_restores_title_but_not_the_prior_full_canonical_digest() {
    let dir = temp_dir("undo-digest");
    let mut program = SuperPersonaProgram::new_project("G2 undo digest").unwrap();
    let base_title = program.title().to_string();
    let base = program.snapshot().canonical_digest().unwrap();
    let base_editable = program.editable_digest().unwrap();

    let changed = program
        .apply(0, title("Changed title"), "g2-probe", None)
        .unwrap();
    let after_change = program.snapshot().canonical_digest().unwrap();
    let after_change_editable = program.editable_digest().unwrap();
    assert_ne!(base, after_change);
    assert_ne!(base_editable, after_change_editable);

    let undo = program.undo(changed.new_revision).unwrap();
    assert_eq!(undo.new_revision, 2);
    // The editable title is restored, but the full project digest is not:
    // revision, parent_revision and the append-only edit_log advanced.
    assert_eq!(program.title(), base_title);
    assert_ne!(program.snapshot().canonical_digest().unwrap(), base);
    assert_eq!(program.editable_digest().unwrap(), base_editable);

    // Round 24: the undo stack is empty after one undo, and redo restores the
    // prior canonical content as a new revision.
    assert!(matches!(
        program.undo(undo.new_revision),
        Err(SuperPersonaError::NothingToUndo { revision: 2 })
    ));
    let again = program.redo(undo.new_revision).unwrap();
    assert_eq!(again.new_revision, 3);
    assert_eq!(program.title(), "Changed title");
    assert_eq!(program.editable_digest().unwrap(), after_change_editable);
    let back = program.undo(again.new_revision).unwrap();
    assert_eq!(back.new_revision, 4);
    assert_eq!(program.title(), base_title);
    assert_eq!(program.editable_digest().unwrap(), base_editable);

    let saved = program.save(&dir).unwrap();
    let reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(
        reopened.snapshot().canonical_digest().unwrap(),
        program.snapshot().canonical_digest().unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn two_independent_opens_cannot_apply_or_save_a_stale_base_revision() {
    let (dir, path) = saved_new_project("two-writers");
    let mut studio_writer = SuperPersonaProgram::open(&path).unwrap();
    let mut cli_writer = SuperPersonaProgram::open(&path).unwrap();

    let studio_receipt = studio_writer
        .apply(0, title("Studio writer"), "studio", None)
        .unwrap();
    assert_eq!(studio_receipt.new_revision, 1);
    studio_writer.save(&dir).unwrap();
    let after_studio_save = std::fs::read(&path).unwrap();

    // The CLI writer still has a rev-0 in-memory view. Both apply and save
    // must now fail with the typed stale error before mutating anything.
    let stale_apply = cli_writer
        .apply(0, title("CLI writer"), "cli", None)
        .unwrap_err();
    assert!(
        matches!(
            stale_apply,
            SuperPersonaError::StaleRevision {
                expected: 0,
                actual: 1
            }
        ),
        "unexpected apply error: {stale_apply:?}"
    );
    assert_eq!(cli_writer.revision(), 0);
    assert!(cli_writer.history().is_empty());

    let stale_save = cli_writer.save(&dir).unwrap_err();
    assert!(
        matches!(
            stale_save,
            SuperPersonaError::StaleRevision {
                expected: 0,
                actual: 1
            }
        ),
        "unexpected save error: {stale_save:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), after_studio_save);

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 1);
    assert_eq!(reopened.title(), "Studio writer");
    assert_eq!(reopened.history().len(), 1);

    // Saving updates the writer's baseline: the next apply/save at revision 1
    // is accepted again.
    studio_writer
        .apply(1, title("Studio writer two"), "studio", None)
        .unwrap();
    studio_writer.save(&dir).unwrap();
    assert_eq!(SuperPersonaProgram::open(&path).unwrap().revision(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn two_opens_both_apply_before_save_but_only_one_can_persist() {
    let (dir, path) = saved_new_project("two-applies");
    let mut first = SuperPersonaProgram::open(&path).unwrap();
    let mut second = SuperPersonaProgram::open(&path).unwrap();

    // Both in-memory optimistic checks were made against the same unchanged
    // file. The save CAS is the final guard: only one write may win.
    first
        .apply(0, title("First writer"), "first", None)
        .unwrap();
    second
        .apply(0, title("Second writer"), "second", None)
        .unwrap();

    first.save(&dir).unwrap();
    let after_first_save = std::fs::read(&path).unwrap();
    let stale_save = second.save(&dir).unwrap_err();
    assert!(
        matches!(
            stale_save,
            SuperPersonaError::StaleRevision {
                expected: 0,
                actual: 1
            }
        ),
        "unexpected save error: {stale_save:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), after_first_save);

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 1);
    assert_eq!(reopened.title(), "First writer");
    assert_eq!(reopened.history().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_saves_from_the_same_base_have_exactly_one_winner() {
    let (dir, path) = saved_new_project("concurrent-save");
    let mut first = SuperPersonaProgram::open(&path).unwrap();
    let mut second = SuperPersonaProgram::open(&path).unwrap();
    first
        .apply(0, title("First writer"), "first", None)
        .unwrap();
    second
        .apply(0, title("Second writer"), "second", None)
        .unwrap();

    let barrier = Arc::new(Barrier::new(3));
    let first_dir = dir.clone();
    let first_barrier = Arc::clone(&barrier);
    let first_thread = thread::spawn(move || {
        first_barrier.wait();
        first.save(&first_dir)
    });
    let second_dir = dir.clone();
    let second_barrier = Arc::clone(&barrier);
    let second_thread = thread::spawn(move || {
        second_barrier.wait();
        second.save(&second_dir)
    });
    barrier.wait();

    let results = [first_thread.join().unwrap(), second_thread.join().unwrap()];
    let mut successes = 0;
    let mut stale_failures = 0;
    for result in results {
        match result {
            Ok(_) => successes += 1,
            Err(error) => {
                assert!(
                    matches!(
                        error,
                        SuperPersonaError::StaleRevision {
                            expected: 0,
                            actual: 1
                        }
                    ),
                    "unexpected concurrent save error: {error:?}"
                );
                stale_failures += 1;
            }
        }
    }
    assert_eq!(successes, 1);
    assert_eq!(stale_failures, 1);
    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 1);
    assert_eq!(reopened.history().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

fn reference_file(name: &str) -> Option<String> {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(name),
    )
    .ok()
}

#[test]
fn rights_gate_maps_policy_denial_to_typed_rights_violation() {
    let program = SuperPersonaProgram::new_project("G2 rights precondition").unwrap();
    let policy = RightsPolicy::new(["MPL-2.0"]);

    let mut allowed = RightsLedger::new();
    allowed.insert(RightsRecord::new(
        "textures/skin.png",
        "MPL-2.0",
        RedistributionClass::Redistributable,
    ));
    let cleared = program
        .gate_redistributable_export(&policy, &allowed)
        .unwrap();
    assert_eq!(cleared.asset_ids, vec!["textures/skin.png"]);

    let mut unknown = RightsLedger::new();
    unknown.insert(RightsRecord::new(
        "textures/unknown.png",
        "LicenseRef-Unknown",
        RedistributionClass::Redistributable,
    ));
    let error = program
        .gate_redistributable_export(&policy, &unknown)
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::RightsViolation(_)),
        "{error:?}"
    );
    assert!(error.to_string().contains("unknown licence"));

    let mut local_only = RightsLedger::new();
    local_only.insert(RightsRecord::new(
        "textures/local.png",
        "MPL-2.0",
        RedistributionClass::UserProjectOnly,
    ));
    let error = program
        .gate_redistributable_export(&policy, &local_only)
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::RightsViolation(_)),
        "{error:?}"
    );
    assert!(error.to_string().contains("not redistributable"));
    assert_eq!(program.revision(), 0);
}

#[test]
fn replace_look_with_unresolved_texture_ref_is_typed_and_atomic() {
    let (Some(inspection_text), Some(look_text)) = (
        reference_file("port_mounts/persona-mc-tina-inspection.json"),
        reference_file("port_mounts/persona-mc-tina-look.json"),
    ) else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping unresolved look precondition test: port_mounts fixtures are absent"));
        return;
    };
    let inspection: MhpkgInspection = serde_json::from_str(&inspection_text).unwrap();
    let look = MhpkgLookSpec::from_json_str(&look_text).unwrap();
    let project = SuperPersonaProject::from_inspection(inspection, None, None, None).unwrap();
    let mut program = SuperPersonaProgram::from_project(project).unwrap();
    let before = program.snapshot().clone();

    let error = program
        .apply(
            0,
            SuperPersonaCommand::ReplaceLook { look: look.clone() },
            "g2-probe",
            None,
        )
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::UnresolvedRefs(_)),
        "{error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("unresolved look texture override")
    );
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    // Removing the one unresolved external override makes the same look a
    // valid replacement for this plan (shows the rejection is specific).
    let mut without_unresolved = look;
    without_unresolved
        .skin_settings
        .texture_material_overrides
        .texture_overrides
        .body
        .remove("Body_Underwear_Mask");
    let receipt = program
        .apply(
            0,
            SuperPersonaCommand::ReplaceLook {
                look: without_unresolved,
            },
            "g2-probe",
            None,
        )
        .unwrap();
    assert_eq!(receipt.new_revision, 1);
}

#[test]
fn identity_sculpt_topology_mismatch_is_typed() {
    let rest = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let triangles = [[0_u32, 1, 2]];
    SuperPersonaProgram::validate_identity_sculpt_topology(&rest, &triangles, &rest, &triangles)
        .unwrap();

    let other_triangles = [[2_u32, 1, 0]];
    let error = SuperPersonaProgram::validate_identity_sculpt_topology(
        &rest,
        &triangles,
        &rest,
        &other_triangles,
    )
    .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::TopologyMismatch(_)),
        "{error:?}"
    );

    let short_sculpt = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let error = SuperPersonaProgram::validate_identity_sculpt_topology(
        &rest,
        &triangles,
        &short_sculpt,
        &triangles,
    )
    .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::TopologyMismatch(_)),
        "{error:?}"
    );
}

#[test]
fn look_unsupported_setting_is_typed_unsupported_capability() {
    let Some(look_text) = reference_file("port_mounts/persona-mc-tina-look.json") else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping look capability precondition test: fixture is absent"));
        return;
    };
    let look = MhpkgLookSpec::from_json_str(&look_text).unwrap();
    SuperPersonaProgram::check_look_setting_capability(&look, "skin_settings.freckles.density")
        .unwrap();
    let error =
        SuperPersonaProgram::check_look_setting_capability(&look, "eyes_settings").unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::UnsupportedCapability(_)),
        "{error:?}"
    );
    assert!(error.to_string().contains("retained but not supported"));
    let error =
        SuperPersonaProgram::check_look_setting_capability(&look, "not.a.setting").unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::Validation(_)),
        "{error:?}"
    );
}

#[test]
fn source_scope_rejection_is_typed_unsupported_capability_and_atomic() {
    let Some(document_text) =
        reference_file("port_mounts/persona-tina-g1-runtime/Tina.persona.json")
    else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping source scope precondition test: fixture is absent"));
        return;
    };
    let mut value: serde_json::Value = serde_json::from_str(&document_text).unwrap();
    value["source"]["relative_path"] = serde_json::Value::String("../escape.glb".to_string());
    let document: CharacterDocument = serde_json::from_value(value).unwrap();
    let mut program = SuperPersonaProgram::new_project("G2 source scope precondition").unwrap();
    let before = program.snapshot().clone();

    let error = program
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument { document },
            "g2-probe",
            None,
        )
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::UnsupportedCapability(_)),
        "{error:?}"
    );
    assert!(error.to_string().contains("scope"));
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());
}

#[test]
fn determinism_mismatch_and_unapproved_provider_job_are_typed_preconditions() {
    let program = SuperPersonaProgram::new_project("G2 digest precondition").unwrap();
    let digest = program.snapshot().canonical_digest().unwrap();
    program.require_canonical_digest(&digest).unwrap();
    let error = program
        .require_canonical_digest(&"0".repeat(64))
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::DeterminismMismatch(_)),
        "{error:?}"
    );

    let mut ledger = ProviderJobLedger::default();
    let request = ProviderRequest {
        provider: Provider::Meshy,
        operation: Operation::Generate,
        project: "g2-provider-precondition".to_string(),
        payload_digest: "a".repeat(64),
        estimate: CostEstimate {
            units: 1,
            unit_name: "credits".to_string(),
        },
    };
    ledger.draft("job-1", request).unwrap();
    let error = SuperPersonaProgram::require_provider_job_approved(&ledger, "job-1").unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::JobNotApproved(_)),
        "{error:?}"
    );
    let review_digest = ledger.get("job-1").unwrap().review_digest();
    ledger.approve("job-1", &review_digest).unwrap();
    SuperPersonaProgram::require_provider_job_approved(&ledger, "job-1").unwrap();
    let error = SuperPersonaProgram::require_provider_job_approved(&ledger, "missing").unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::Validation(_)),
        "{error:?}"
    );
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn identity_sculpt_command_owns_typed_topology_rejection_atomically() {
    let rest = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let triangles = vec![[0_u32, 1, 2]];
    let good = SuperPersonaIdentitySculpt {
        rest: rest.clone(),
        triangles: triangles.clone(),
        sculpt_positions: rest.clone(),
        sculpt_triangles: triangles.clone(),
    };
    let mut bad = good.clone();
    bad.sculpt_triangles = vec![[2_u32, 1, 0]];

    let mut program = SuperPersonaProgram::new_project("G2 topology command owner").unwrap();
    let before = program.snapshot().clone();
    let error = program
        .apply(
            0,
            SuperPersonaCommand::SetIdentitySculpt { sculpt: bad },
            "g2-probe",
            Some("sculpt-next"),
        )
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::TopologyMismatch(_)),
        "{error:?}"
    );
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    // The rejected request id is not consumed by the successful command.
    let receipt = program
        .apply(
            0,
            SuperPersonaCommand::SetIdentitySculpt {
                sculpt: good.clone(),
            },
            "g2-probe",
            Some("sculpt-next"),
        )
        .unwrap();
    assert_eq!(receipt.new_revision, 1);
    assert_eq!(
        receipt.changed_components,
        vec!["identity_sculpt".to_string()]
    );
    assert_eq!(program.snapshot().identity_sculpt.as_ref(), Some(&good));

    let undo = program.undo(1).unwrap();
    assert_eq!(undo.new_revision, 2);
    assert!(program.snapshot().identity_sculpt.is_none());
    assert_eq!(
        program.editable_digest().unwrap(),
        before.editable_digest().unwrap()
    );
}

#[test]
fn provider_job_submission_command_owns_typed_job_not_approved_atomically() {
    let exact_request = b"provider exact request bytes".to_vec();
    let request = ProviderRequest {
        provider: Provider::Meshy,
        operation: Operation::Generate,
        project: "g2-provider-command-owner".to_string(),
        payload_digest: sha256_hex(&exact_request),
        estimate: CostEstimate {
            units: 1,
            unit_name: "credits".to_string(),
        },
    };
    let mut ledger = ProviderJobLedger::default();
    ledger.draft("job-1", request).unwrap();

    let mut program = SuperPersonaProgram::new_project("G2 provider command owner").unwrap();
    let before = program.snapshot().clone();
    let error = program
        .apply(
            0,
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger: ledger.clone(),
                job_id: "job-1".to_string(),
                exact_request: exact_request.clone(),
            },
            "g2-probe",
            Some("job-next"),
        )
        .unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::JobNotApproved(_)),
        "{error:?}"
    );
    assert_eq!(program.snapshot(), &before);
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    let review_digest = ledger.get("job-1").unwrap().review_digest();
    ledger.approve("job-1", &review_digest).unwrap();
    let receipt = program
        .apply(
            0,
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger: ledger.clone(),
                job_id: "job-1".to_string(),
                exact_request: exact_request.clone(),
            },
            "g2-probe",
            Some("job-next"),
        )
        .unwrap();
    assert_eq!(receipt.new_revision, 1);
    assert_eq!(
        receipt.changed_components,
        vec!["provider_job_ledger".to_string()]
    );
    assert!(matches!(
        program
            .snapshot()
            .provider_job_ledger
            .as_ref()
            .unwrap()
            .get("job-1")
            .unwrap()
            .state(),
        ProviderJobState::Submitting
    ));

    let undo = program.undo(1).unwrap();
    assert_eq!(undo.new_revision, 2);
    assert!(program.snapshot().provider_job_ledger.is_none());
    assert_eq!(
        program.editable_digest().unwrap(),
        before.editable_digest().unwrap()
    );
}
