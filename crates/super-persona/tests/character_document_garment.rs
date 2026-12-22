// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 28 minimal garment family: a validated receipt for a self-contained
//! skinned garment GLB sidecar, with revisioned set/clear program commands.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
    MAX_CHARACTER_GARMENT_GLB_BYTES, SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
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
            "persona-garment-command-test-{}-{id}",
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

/// A small, structurally valid, self-contained glTF 2.0 garment GLB with one
/// skinned triangle: POSITION (3x VEC3), JOINTS_0 (3x VEC4 u16), WEIGHTS_0
/// (3x VEC4 f32), indices (3x SCALAR u16) in one embedded BIN buffer.
fn garment_glb() -> Vec<u8> {
    let positions: Vec<f32> = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
    let joints: Vec<u16> = vec![0; 12];
    let weights: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let indices: Vec<u16> = vec![0, 1, 2];
    let mut bin = Vec::new();
    for value in &positions {
        bin.extend(value.to_le_bytes());
    }
    for value in &joints {
        bin.extend(value.to_le_bytes());
    }
    for value in &weights {
        bin.extend(value.to_le_bytes());
    }
    for value in &indices {
        bin.extend(value.to_le_bytes());
    }
    let buffer_bytes = bin.len() as u32;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
        "skins": [{"joints": [1]}],
        "meshes": [{
            "name": "Garment",
            "primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                "indices": 3,
                "mode": 4
            }]
        }],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [0.5, 0.5, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24},
            {"buffer": 0, "byteOffset": 60, "byteLength": 48},
            {"buffer": 0, "byteOffset": 108, "byteLength": 6}
        ],
        "buffers": [{"byteLength": buffer_bytes}]
    });
    let mut json = serde_json::to_vec(&json).unwrap();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend((total as u32).to_le_bytes());
    bytes.extend((json.len() as u32).to_le_bytes());
    bytes.extend(b"JSON");
    bytes.extend(json);
    bytes.extend((bin.len() as u32).to_le_bytes());
    bytes.extend(b"BIN\0");
    bytes.extend(bin);
    bytes
}

fn write_garment(fixture: &Fixture, relative: &str) -> PathBuf {
    let path = fixture.project.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, garment_glb()).unwrap();
    path
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

#[test]
fn validated_garment_attachment_checks_glb_bytes_bounds_and_roundtrips() {
    let fixture = Fixture::new();
    let document = fixture.create();
    assert!(document.garment_attachments().is_empty());
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("garments").is_none());
    let top_glb = write_garment(&fixture, "Outfits/Top.glb");
    let top_bytes = fs::read(&top_glb).unwrap();
    assert!(top_bytes.len() > 20);

    let attachment = document
        .validated_garment_attachment(&fixture.document, "outfit_top", &top_glb)
        .unwrap();
    assert_eq!(attachment.garment_id, "outfit_top");
    assert_eq!(attachment.relative_path, "Outfits/Top.glb");
    assert_eq!(attachment.bytes, top_bytes.len() as u64);
    assert_eq!(
        attachment.sha256,
        format!("{:x}", Sha256::digest(&top_bytes))
    );
    // Validation does not mutate the document.
    assert_eq!(document.revision(), 0);
    assert!(document.garment_attachments().is_empty());

    let attached = document
        .with_revised_garment_attachment(attachment.clone())
        .unwrap();
    assert_eq!(attached.revision(), 1);
    assert_eq!(attached.garment_attachment("outfit_top"), Some(&attachment));
    assert_eq!(
        attached
            .with_revised_garment_attachment(attachment.clone())
            .unwrap(),
        attached
    );
    document
        .verify_garment_attachment(&fixture.document, &attachment)
        .unwrap();
    let raw: serde_json::Value = serde_json::to_value(&attached).unwrap();
    assert_eq!(
        raw["garments"]["outfit_top"]["relative_path"],
        "Outfits/Top.glb"
    );
    assert_eq!(
        raw["garments"]["outfit_top"]["sha256"],
        format!("{:x}", Sha256::digest(&top_bytes))
    );

    // JSON round-trip and validate.
    let reparsed: CharacterDocument =
        serde_json::from_str(&serde_json::to_string(&attached).unwrap()).unwrap();
    reparsed.validate_in_memory().unwrap();
    assert_eq!(reparsed, attached);

    // A second attachment and clear/failed-clear semantics.
    let bottom_glb = write_garment(&fixture, "Outfits/Bottom.glb");
    let bottom_receipt = document
        .validated_garment_attachment(&fixture.document, "outfit_bottom", &bottom_glb)
        .unwrap();
    let both = attached
        .with_revised_garment_attachment(bottom_receipt)
        .unwrap();
    assert_eq!(both.revision(), 2);
    assert_eq!(both.garment_attachments().len(), 2);
    let only_bottom = both.with_removed_garment_attachment("outfit_top").unwrap();
    assert_eq!(only_bottom.revision(), 3);
    assert!(only_bottom.garment_attachment("outfit_top").is_none());
    assert_eq!(only_bottom.garment_attachments().len(), 1);
    assert!(matches!(
        only_bottom.with_removed_garment_attachment("outfit_top"),
        Err(CharacterDocumentError::Garment(_))
    ));

    // Structurally invalid receipts are rejected; out-of-bounds byte fields are
    // rejected without touching the document.
    let mut bad_id = attachment.clone();
    bad_id.garment_id = "bad/id".into();
    assert!(matches!(
        attached.with_revised_garment_attachment(bad_id),
        Err(CharacterDocumentError::Garment(_))
    ));
    let mut too_large = attachment.clone();
    too_large.bytes = MAX_CHARACTER_GARMENT_GLB_BYTES + 1;
    assert!(matches!(
        attached.with_revised_garment_attachment(too_large),
        Err(CharacterDocumentError::Garment(_))
    ));
    let mut bad_hash = attachment.clone();
    bad_hash.sha256 = "zz".into();
    assert!(matches!(
        attached.with_revised_garment_attachment(bad_hash),
        Err(CharacterDocumentError::Garment(_))
    ));
    assert_eq!(attached.revision(), 1);

    // A one-byte sidecar change is detected against the stored receipt.
    let mut changed = top_bytes.clone();
    *changed.last_mut().unwrap() ^= 1;
    fs::write(&top_glb, &changed).unwrap();
    assert!(matches!(
        document.verify_garment_attachment(&fixture.document, &attachment),
        Err(CharacterDocumentError::Garment(_))
    ));
    fs::write(&top_glb, &top_bytes).unwrap();
    document
        .verify_garment_attachment(&fixture.document, &attachment)
        .unwrap();

    // Non-garment bytes (the source GLB has no mesh/skin) are refused at
    // validation. Sidecars outside the document folder are refused too.
    let not_garment = fixture.project.join("Outfits/NotGarment.glb");
    fs::copy(&fixture.source, &not_garment).unwrap();
    assert!(matches!(
        document.validated_garment_attachment(&fixture.document, "bad", &not_garment),
        Err(CharacterDocumentError::Garment(_))
    ));
    let outside = fixture.root.join("outside.glb");
    fs::copy(&top_glb, &outside).unwrap();
    assert!(matches!(
        document.validated_garment_attachment(&fixture.document, "outfit_top", &outside),
        Err(CharacterDocumentError::Garment(_))
    ));

    // Forged on-disk bytes with a map key/garment_id mismatch fail validation.
    let mut mismatched: serde_json::Value = serde_json::to_value(&attached).unwrap();
    let entry = mismatched["garments"]
        .as_object_mut()
        .unwrap()
        .remove("outfit_top")
        .unwrap();
    mismatched["garments"]
        .as_object_mut()
        .unwrap()
        .insert("other_id".to_string(), entry);
    let mismatched: CharacterDocument = serde_json::from_value(mismatched).unwrap();
    assert!(matches!(
        mismatched.validate_in_memory(),
        Err(CharacterDocumentError::Garment(_))
    ));
}

#[test]
fn program_garment_commands_validate_atomically_and_survive_undo_redo_reopen() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let top_glb = write_garment(&fixture, "Outfits/Top.glb");
    let bottom_glb = write_garment(&fixture, "Outfits/Bottom.glb");
    let top = document
        .validated_garment_attachment(&fixture.document, "outfit_top", &top_glb)
        .unwrap();
    let bottom = document
        .validated_garment_attachment(&fixture.document, "outfit_bottom", &bottom_glb)
        .unwrap();
    let mut program = SuperPersonaProgram::new_project("Garment command").unwrap();

    // No document: validation error, nothing recorded.
    let missing_doc = program
        .apply(
            0,
            SuperPersonaCommand::SetCharacterGarment {
                garment: top.clone(),
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(missing_doc, SuperPersonaError::Validation(_)));
    assert!(
        missing_doc
            .to_string()
            .contains("no character document is attached")
    );
    assert_eq!(program.revision(), 0);
    assert!(program.history().is_empty());

    program
        .apply(0, attach(document.clone()), "user", Some("attach"))
        .unwrap();
    let base_digest = program.editable_digest().unwrap();
    assert!(
        program
            .character_document()
            .unwrap()
            .garment_attachments()
            .is_empty()
    );

    let set_top = program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterGarment {
                garment: top.clone(),
            },
            "user",
            Some("garment-top"),
        )
        .unwrap();
    assert_eq!(set_top.new_revision, 2);
    assert_eq!(set_top.changed_components, vec!["character".to_string()]);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .garment_attachment("outfit_top"),
        Some(&top)
    );
    let top_digest = program.editable_digest().unwrap();
    assert_ne!(top_digest, base_digest);

    // Same request id replays; stale expected revision is rejected atomically.
    let after_top = program.snapshot().clone();
    assert_eq!(
        program
            .apply(
                1,
                SuperPersonaCommand::SetCharacterGarment {
                    garment: top.clone(),
                },
                "another actor",
                Some("garment-top"),
            )
            .unwrap(),
        set_top
    );
    assert_eq!(program.snapshot(), &after_top);
    let stale = program
        .apply(
            1,
            SuperPersonaCommand::ClearCharacterGarment {
                garment_id: "outfit_top".into(),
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
    assert_eq!(program.snapshot(), &after_top);

    // A structurally invalid receipt is rejected before commit (request id is
    // not consumed); a new valid command can reuse that id.
    let mut bad_attachment = top.clone();
    bad_attachment.garment_id = "bad id".into();
    let before_bad = program.snapshot().clone();
    let bad = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterGarment {
                garment: bad_attachment,
            },
            "user",
            Some("garment-next"),
        )
        .unwrap_err();
    assert!(matches!(bad, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before_bad);
    assert_eq!(program.revision(), 2);
    assert_eq!(program.history().len(), 2);

    let set_bottom = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterGarment {
                garment: bottom.clone(),
            },
            "user",
            Some("garment-next"),
        )
        .unwrap();
    assert_eq!(set_bottom.new_revision, 3);
    assert_eq!(program.character_revision(), Some(2));
    let both_digest = program.editable_digest().unwrap();
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .garment_attachments()
            .len(),
        2
    );

    // Clearing an unknown garment is an explicit validation error, not a no-op.
    let before_unknown = program.snapshot().clone();
    let unknown = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterGarment {
                garment_id: "outfit_missing".into(),
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(unknown, SuperPersonaError::Validation(_)));
    assert!(unknown.to_string().contains("not attached"));
    assert_eq!(program.snapshot(), &before_unknown);

    let clear_top = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterGarment {
                garment_id: "outfit_top".into(),
            },
            "user",
            Some("garment-clear"),
        )
        .unwrap();
    assert_eq!(clear_top.new_revision, 4);
    assert_eq!(program.character_revision(), Some(3));
    assert!(
        program
            .character_document()
            .unwrap()
            .garment_attachment("outfit_top")
            .is_none()
    );
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .garment_attachments()
            .len(),
        1
    );
    let cleared_digest = program.editable_digest().unwrap();
    assert_ne!(cleared_digest, both_digest);

    // Undo/redo restores exact earlier document snapshots/digests.
    let undo_clear = program.undo(4).unwrap();
    assert_eq!(undo_clear.new_revision, 5);
    assert_eq!(program.editable_digest().unwrap(), both_digest);
    assert_eq!(program.character_revision(), Some(2));
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .garment_attachment("outfit_top"),
        Some(&top)
    );
    let undo_bottom = program.undo(5).unwrap();
    assert_eq!(undo_bottom.new_revision, 6);
    assert_eq!(program.editable_digest().unwrap(), top_digest);
    assert_eq!(program.character_revision(), Some(1));
    let undo_top = program.undo(6).unwrap();
    assert_eq!(undo_top.new_revision, 7);
    assert_eq!(program.editable_digest().unwrap(), base_digest);
    assert_eq!(program.character_revision(), Some(0));
    assert!(
        program
            .character_document()
            .unwrap()
            .garment_attachments()
            .is_empty()
    );
    let redo_top = program.redo(7).unwrap();
    assert_eq!(redo_top.new_revision, 8);
    assert_eq!(program.editable_digest().unwrap(), top_digest);
    let redo_bottom = program.redo(8).unwrap();
    assert_eq!(redo_bottom.new_revision, 9);
    assert_eq!(program.editable_digest().unwrap(), both_digest);
    let redo_clear = program.redo(9).unwrap();
    assert_eq!(redo_clear.new_revision, 10);
    assert_eq!(program.editable_digest().unwrap(), cleared_digest);

    // Save at the cleared state, reopen, undo back to the two-garment state,
    // and verify the persisted JSON pins both sidecars by path/hash/bytes.
    let dir = fixture.root.join("program_out");
    let saved = program.save(&dir).unwrap();
    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert_eq!(
        reopened
            .character_document()
            .unwrap()
            .garment_attachments()
            .len(),
        1
    );
    let undo_after_reload = reopened.undo(10).unwrap();
    assert_eq!(undo_after_reload.new_revision, 11);
    assert_eq!(reopened.editable_digest().unwrap(), both_digest);
    let saved_both = reopened.save(&dir).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved_both).unwrap()).unwrap();
    assert_eq!(
        raw["character_document"]["garments"]["outfit_top"]["relative_path"],
        "Outfits/Top.glb"
    );
    assert_eq!(
        raw["character_document"]["garments"]["outfit_top"]["sha256"],
        top.sha256.as_str()
    );
    assert_eq!(
        raw["character_document"]["garments"]["outfit_bottom"]["bytes"],
        bottom.bytes as u64
    );
    assert_eq!(raw["character_document"]["revision"], 2);
    assert_eq!(raw["revision"], 11);
    let reopened_again = SuperPersonaProgram::open(&saved_both).unwrap();
    let doc = reopened_again.character_document().unwrap();
    assert_eq!(doc.garment_attachment("outfit_top"), Some(&top));
    assert_eq!(doc.garment_attachment("outfit_bottom"), Some(&bottom));
    // Stored sidecars can still be verified against their exact bytes.
    reopened_again
        .character_document()
        .unwrap()
        .verify_garment_attachment(&fixture.document, &top)
        .unwrap();
    reopened_again
        .character_document()
        .unwrap()
        .verify_garment_attachment(&fixture.document, &bottom)
        .unwrap();
}
