// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 25 provenance/rights family: a validated per-asset rights ledger on
//! CharacterDocument, program commands that set/clear it through the revision
//! ledger, and the export gate as a typed precondition.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
    RedistributionClass, RightsLedger, RightsPolicy, RightsPolicyError, RightsRecord,
    SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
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
        let root =
            std::env::temp_dir().join(format!("persona-rights-test-{}-{id}", std::process::id()));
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

fn policy() -> RightsPolicy {
    RightsPolicy::new(["MPL-2.0", "LicenseRef-Foreplay-Original"])
}

fn good_ledger() -> RightsLedger {
    let mut ledger = RightsLedger::new();
    ledger.insert(RightsRecord::new(
        "assets/hero.glb",
        "LicenseRef-Foreplay-Original",
        RedistributionClass::Redistributable,
    ));
    ledger
}

fn unknown_license_ledger() -> RightsLedger {
    let mut ledger = good_ledger();
    ledger.insert(RightsRecord::new(
        "assets/mystery.png",
        "LicenseRef-Nobody-Knows-1.0",
        RedistributionClass::Redistributable,
    ));
    ledger
}

fn invalid_ledger() -> RightsLedger {
    let mut ledger = RightsLedger::new();
    ledger.insert(RightsRecord::new(
        "   ",
        "MPL-2.0",
        RedistributionClass::Redistributable,
    ));
    ledger
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

#[test]
fn rights_ledger_round_trips_file_history_gate_and_validation() {
    let fixture = Fixture::new();
    let document = fixture.create();
    assert_eq!(document.rights_ledger(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("rights_ledger").is_none());

    let good = good_ledger();
    let published =
        CharacterDocument::publish_rights_ledger(&fixture.document, 0, Some(good.clone())).unwrap();
    assert_eq!(published.revision(), 1);
    assert_eq!(published.rights_ledger(), Some(&good));
    assert_eq!(
        published
            .rights_ledger()
            .unwrap()
            .gate_redistributable_export(&policy()),
        Ok(super_persona::RedistributableExport {
            asset_ids: vec!["assets/hero.glb".to_string()]
        })
    );
    assert_eq!(published.controls(), document.controls());
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert_eq!(
        raw["rights_ledger"]["entries"]["assets/hero.glb"]["license_id"],
        "LicenseRef-Foreplay-Original"
    );
    assert_eq!(
        CharacterDocument::publish_rights_ledger(&fixture.document, 1, Some(good.clone())).unwrap(),
        published
    );

    // A malformed ledger (blank asset id) is rejected before any write.
    let invalid = invalid_ledger();
    assert!(invalid.validate().is_err());
    let saved = fs::read(&fixture.document).unwrap();
    let error =
        CharacterDocument::publish_rights_ledger(&fixture.document, 1, Some(invalid.clone()))
            .unwrap_err();
    assert!(matches!(error, CharacterDocumentError::Rights(_)));
    assert_eq!(fs::read(&fixture.document).unwrap(), saved);
    let error = published
        .with_revised_rights_ledger(Some(invalid))
        .unwrap_err();
    assert!(matches!(error, CharacterDocumentError::Rights(_)));
    assert_eq!(published.revision(), 1);
    assert_eq!(
        published
            .with_revised_rights_ledger(Some(good.clone()))
            .unwrap(),
        published
    );

    // Unknown licences are a valid stored ledger state and a gate refusal,
    // not a malformed ledger.
    let unknown = unknown_license_ledger();
    assert!(unknown.validate().is_ok());
    assert!(matches!(
        unknown.gate_redistributable_export(&policy()),
        Err(RightsPolicyError::UnknownLicense { .. })
    ));
    let unknown_published =
        CharacterDocument::publish_rights_ledger(&fixture.document, 1, Some(unknown.clone()))
            .unwrap();
    assert_eq!(unknown_published.revision(), 2);
    assert_eq!(unknown_published.rights_ledger(), Some(&unknown));
    let error = unknown_published
        .rights_ledger()
        .unwrap()
        .gate_redistributable_export(&policy())
        .unwrap_err();
    assert!(matches!(
        error,
        RightsPolicyError::UnknownLicense { ref asset_id, .. } if asset_id == "assets/mystery.png"
    ));

    // Non-redistributable records are also valid state and gate refusals.
    let mut local_only = RightsLedger::new();
    local_only.insert(RightsRecord::new(
        "assets/reference.png",
        "MPL-2.0",
        RedistributionClass::UserProjectOnly,
    ));
    assert!(local_only.validate().is_ok());
    assert!(matches!(
        local_only.gate_redistributable_export(&policy()),
        Err(RightsPolicyError::NotRedistributable { .. })
    ));
    let local_doc =
        CharacterDocument::publish_rights_ledger(&fixture.document, 2, Some(local_only)).unwrap();
    assert_eq!(local_doc.revision(), 3);

    // Scene pins and history copy carry the revision's own ledger.
    let scene = fixture.project.join("Scene.fscn");
    let (pinned0, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 0).unwrap();
    assert_eq!(pinned0.rights_ledger(), None);
    let (pinned1, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 1).unwrap();
    assert_eq!(pinned1.rights_ledger(), Some(&good));
    assert_eq!(
        pinned1
            .rights_ledger()
            .unwrap()
            .gate_redistributable_export(&policy())
            .unwrap()
            .asset_ids,
        vec!["assets/hero.glb".to_string()]
    );
    let (pinned2, _) =
        CharacterDocument::resolve_scene_reference(&scene, "Hero.persona.json", 2).unwrap();
    assert_eq!(pinned2.rights_ledger(), Some(&unknown));
    let export = fixture.root.join("export");
    let copied = CharacterDocument::copy_history_to(&fixture.document, &export).unwrap();
    assert_eq!(
        CharacterDocument::open(&copied).unwrap().rights_ledger(),
        local_doc.rights_ledger()
    );

    // `None` clears the field, is idempotent and omits it from JSON.
    let cleared = CharacterDocument::publish_rights_ledger(&fixture.document, 3, None).unwrap();
    assert_eq!(cleared.revision(), 4);
    assert_eq!(cleared.rights_ledger(), None);
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("rights_ledger").is_none());
    assert_eq!(
        CharacterDocument::publish_rights_ledger(&fixture.document, 4, None).unwrap(),
        cleared
    );

    // A ledger whose JSON map key does not match its record asset_id is
    // rejected on read; it cannot enter the document silently.
    let mut mismatched: serde_json::Value = serde_json::from_slice(&saved).unwrap();
    let entries = mismatched["rights_ledger"]["entries"]
        .as_object_mut()
        .unwrap();
    let record = entries.remove("assets/hero.glb").unwrap();
    entries.insert("assets/other.glb".to_string(), record);
    fs::write(
        &fixture.document,
        serde_json::to_vec_pretty(&mismatched).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        CharacterDocument::open(&fixture.document),
        Err(CharacterDocumentError::Rights(_))
    ));
}

#[test]
fn program_rights_commands_undo_redo_roundtrip_and_export_gate() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let mut program = SuperPersonaProgram::new_project("Rights ledger").unwrap();

    // The gate refuses without a document and without a ledger.
    assert!(matches!(
        program.gate_character_redistributable_export(&policy()),
        Err(SuperPersonaError::RightsViolation(_))
    ));
    let error = program
        .apply(
            0,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: good_ledger(),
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
    let error = program
        .gate_character_redistributable_export(&policy())
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::RightsViolation(_)));
    assert!(error.to_string().contains("no character rights ledger"));

    let good = good_ledger();
    let set_good = program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: good.clone(),
            },
            "user",
            Some("rights-good"),
        )
        .unwrap();
    assert_eq!(set_good.new_revision, 2);
    assert_eq!(set_good.changed_components, vec!["character".to_string()]);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program.character_document().unwrap().rights_ledger(),
        Some(&good)
    );
    assert_eq!(
        program
            .gate_character_redistributable_export(&policy())
            .unwrap()
            .asset_ids,
        vec!["assets/hero.glb".to_string()]
    );
    let good_digest = program.editable_digest().unwrap();

    // Idempotent request replay and stale-revision rejection.
    let after_good = program.snapshot().clone();
    assert_eq!(
        program
            .apply(
                1,
                SuperPersonaCommand::SetCharacterRightsLedger {
                    ledger: good.clone(),
                },
                "other actor",
                Some("rights-good"),
            )
            .unwrap(),
        set_good
    );
    assert_eq!(program.snapshot(), &after_good);
    let stale = program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: unknown_license_ledger(),
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(
        stale,
        SuperPersonaError::StaleRevision {
            expected: 1,
            actual: 2
        }
    ));
    assert_eq!(program.snapshot(), &after_good);

    // An unknown licence is stored (the ledger records it) but the export
    // gate now refuses with the typed rights precondition.
    let unknown = unknown_license_ledger();
    let set_unknown = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: unknown.clone(),
            },
            "user",
            Some("rights-unknown"),
        )
        .unwrap();
    assert_eq!(set_unknown.new_revision, 3);
    assert_eq!(program.character_revision(), Some(2));
    let error = program
        .gate_character_redistributable_export(&policy())
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::RightsViolation(_)));
    assert!(error.to_string().contains("unknown licence"));
    assert_eq!(
        program.character_document().unwrap().rights_ledger(),
        Some(&unknown)
    );
    let unknown_digest = program.editable_digest().unwrap();
    assert_ne!(unknown_digest, good_digest);

    // A malformed ledger is rejected atomically; revision, history, digest and
    // file state are untouched and the request id can still be used.
    let before_invalid = program.snapshot().clone();
    let invalid = invalid_ledger();
    let error = program
        .apply(
            3,
            SuperPersonaCommand::SetCharacterRightsLedger { ledger: invalid },
            "user",
            Some("rights-next"),
        )
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));
    assert!(error.to_string().contains("rights ledger"));
    assert_eq!(program.snapshot(), &before_invalid);
    assert_eq!(program.revision(), 3);
    assert_eq!(program.history().len(), 3);

    let clear = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterRightsLedger,
            "user",
            Some("rights-next"),
        )
        .unwrap();
    assert_eq!(clear.new_revision, 4);
    assert_eq!(program.character_revision(), Some(3));
    assert_eq!(program.character_document().unwrap().rights_ledger(), None);
    let cleared_digest = program.editable_digest().unwrap();
    assert!(matches!(
        program.gate_character_redistributable_export(&policy()),
        Err(SuperPersonaError::RightsViolation(_))
    ));

    // Undo/redo walks ledger states, and the gate follows the current state.
    let undo_clear = program.undo(4).unwrap();
    assert_eq!(undo_clear.new_revision, 5);
    assert_eq!(program.editable_digest().unwrap(), unknown_digest);
    assert_eq!(program.character_revision(), Some(2));
    assert!(matches!(
        program.gate_character_redistributable_export(&policy()),
        Err(SuperPersonaError::RightsViolation(_))
    ));
    let undo_unknown = program.undo(5).unwrap();
    assert_eq!(undo_unknown.new_revision, 6);
    assert_eq!(program.editable_digest().unwrap(), good_digest);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program
            .gate_character_redistributable_export(&policy())
            .unwrap()
            .asset_ids,
        vec!["assets/hero.glb".to_string()]
    );
    let redo_unknown = program.redo(6).unwrap();
    assert_eq!(redo_unknown.new_revision, 7);
    assert_eq!(program.editable_digest().unwrap(), unknown_digest);
    assert!(matches!(
        program.gate_character_redistributable_export(&policy()),
        Err(SuperPersonaError::RightsViolation(_))
    ));
    let redo_clear = program.redo(7).unwrap();
    assert_eq!(redo_clear.new_revision, 8);
    assert_eq!(program.editable_digest().unwrap(), cleared_digest);
    assert_eq!(program.character_document().unwrap().rights_ledger(), None);

    // Undo back to the good ledger, save, reopen and check the persisted JSON
    // plus a redo across the reload boundary.
    program.undo(8).unwrap();
    let undo_to_good = program.undo(9).unwrap();
    assert_eq!(undo_to_good.new_revision, 10);
    assert_eq!(program.editable_digest().unwrap(), good_digest);
    let dir = fixture.root.join("program_out");
    let saved = program.save(&dir).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved).unwrap()).unwrap();
    assert_eq!(
        raw["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]["license_id"],
        "LicenseRef-Foreplay-Original"
    );
    assert_eq!(
        raw["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]["redistribution"],
        "redistributable"
    );
    assert_eq!(raw["character_document"]["revision"], 1);
    assert_eq!(raw["revision"], 10);

    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert_eq!(reopened.editable_digest().unwrap(), good_digest);
    assert_eq!(
        reopened
            .gate_character_redistributable_export(&policy())
            .unwrap()
            .asset_ids,
        vec!["assets/hero.glb".to_string()]
    );
    let redo_after_reload = reopened.redo(10).unwrap();
    assert_eq!(redo_after_reload.new_revision, 11);
    assert_eq!(reopened.editable_digest().unwrap(), unknown_digest);
    assert!(matches!(
        reopened.gate_character_redistributable_export(&policy()),
        Err(SuperPersonaError::RightsViolation(_))
    ));
}

#[test]
fn export_character_document_operation_refuses_unknown_licence_then_passes_cleared_case() {
    let fixture = Fixture::new();
    let mut program = SuperPersonaProgram::new_project("Export operation rights").unwrap();

    // No document: the actual export operation refuses before returning a receipt.
    let error = program.export_character_document(&policy()).unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::RightsViolation(_)),
        "{error:?}"
    );
    assert_eq!(program.revision(), 0);

    program
        .apply(0, attach(fixture.create()), "user", Some("attach"))
        .unwrap();
    program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: good_ledger(),
            },
            "user",
            Some("rights-good"),
        )
        .unwrap();
    let before_export = program.snapshot().clone();
    let receipt = program.export_character_document(&policy()).unwrap();
    assert_eq!(receipt.asset_ids, vec!["assets/hero.glb".to_string()]);
    assert_eq!(receipt.revision, 2);
    assert_eq!(
        receipt.canonical_digest,
        program.snapshot().canonical_digest().unwrap()
    );
    // Export is pure: a successful export has no snapshot/revision side effect.
    assert_eq!(program.snapshot(), &before_export);

    program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: unknown_license_ledger(),
            },
            "user",
            Some("rights-unknown"),
        )
        .unwrap();
    let before_refused_export = program.snapshot().clone();
    let error = program.export_character_document(&policy()).unwrap_err();
    assert!(
        matches!(error, SuperPersonaError::RightsViolation(_)),
        "{error:?}"
    );
    assert!(error.to_string().contains("unknown licence"));
    // The refusal is atomic and there is no partial export payload.
    assert_eq!(program.snapshot(), &before_refused_export);
    assert_eq!(program.revision(), 3);
}
