// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 26 groom command family: validated authored-groom receipts pin the
//! exact binding/curve bytes and source hash; set/clear are revisioned.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterDocumentError, CharacterGroomReceipt, CharacterSourceOrigin,
    CharacterSourceProvenance, GroomCardsReceipt, GroomRenderConfig, SuperPersonaCommand,
    SuperPersonaError, SuperPersonaProgram,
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
            "persona-groom-command-test-{}-{id}",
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

/// The same minimal PGBIND01/PGDRAW01 packet pair used by the existing
/// authored-groom relocation test: one curve over one source triangle.
fn write_valid_groom(fixture: &Fixture) -> (PathBuf, PathBuf, Vec<u8>, Vec<u8>) {
    let source = fs::read(&fixture.source).unwrap();
    let digest = Sha256::digest(&source);
    let mut binding = b"PGBIND01".to_vec();
    binding.extend(digest);
    binding.extend([3_u32, 1, 0, 1, 2].into_iter().flat_map(u32::to_le_bytes));
    binding.extend(
        [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let mut curves = b"PGDRAW01".to_vec();
    curves.extend(digest);
    curves.extend(
        [1_u32, 3, 0, 2, 0, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    curves.extend(
        [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // Triangle
            0.2, 0.3, 0.4, // Tint
            0.0, 0.0, 0.0, 0.00003, // Root
            0.0, 0.0, 0.08, 0.00002, // Tip
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes),
    );
    let binding_file = fixture.project.join("Hair.pgbind");
    let curves_file = fixture.project.join("Hair.pgdraw");
    fs::write(&binding_file, &binding).unwrap();
    fs::write(&curves_file, &curves).unwrap();
    (binding_file, curves_file, binding, curves)
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

#[test]
fn validated_groom_receipt_pins_bytes_source_and_survives_serde() {
    let fixture = Fixture::new();
    let document = fixture.create();
    assert!(document.authored_groom().is_none());
    assert_eq!(document.revision(), 0);
    let (binding_file, curves_file, binding, curves) = write_valid_groom(&fixture);

    let receipt = document
        .validated_authored_groom(&fixture.document, &binding_file, &curves_file)
        .unwrap();
    assert_eq!(receipt.binding_relative_path(), "Hair.pgbind");
    assert_eq!(receipt.curves_relative_path(), "Hair.pgdraw");
    assert_eq!(receipt.binding_bytes(), binding.len() as u64);
    assert_eq!(receipt.curves_bytes(), curves.len() as u64);
    assert_eq!(
        receipt.binding_sha256(),
        format!("{:x}", Sha256::digest(&binding))
    );
    assert_eq!(
        receipt.curves_sha256(),
        format!("{:x}", Sha256::digest(&curves))
    );
    assert_eq!(
        receipt.source_sha256(),
        Some(document.source().sha256.as_str())
    );
    assert_eq!(receipt.source_bytes(), Some(document.source().bytes));
    // Validation does not mutate the document by itself.
    assert_eq!(document.revision(), 0);
    assert!(document.authored_groom().is_none());

    let with_groom = document
        .with_revised_authored_groom(Some(receipt.clone()))
        .unwrap();
    assert_eq!(with_groom.revision(), 1);
    assert_eq!(with_groom.authored_groom(), Some(&receipt));
    assert_eq!(
        with_groom
            .with_revised_authored_groom(Some(receipt.clone()))
            .unwrap(),
        with_groom
    );
    // The receipt decodes into the real AuthoredGroom renderer input.
    let source_bytes = fs::read(&fixture.source).unwrap();
    let decoded = with_groom
        .verified_authored_groom(&fixture.document, &source_bytes)
        .unwrap()
        .unwrap();
    assert_eq!(decoded.curve_count(), 1);
    assert!(decoded.root_count() >= 1);

    // The receipt is a public serializable payload; a JSON round-trip keeps
    // its binding and source pin.
    let receipt_json = serde_json::to_string(&receipt).unwrap();
    let reparsed: CharacterGroomReceipt = serde_json::from_str(&receipt_json).unwrap();
    assert_eq!(reparsed, receipt);
    let document_json = serde_json::to_string(&with_groom).unwrap();
    let reparsed_document: CharacterDocument = serde_json::from_str(&document_json).unwrap();
    reparsed_document.validate_in_memory().unwrap();
    assert_eq!(reparsed_document, with_groom);
    let raw: serde_json::Value = serde_json::from_str(&document_json).unwrap();
    assert_eq!(
        raw["authored_groom"]["binding"]["relative_path"],
        "Hair.pgbind"
    );
    assert_eq!(
        raw["authored_groom"]["source_sha256"],
        document.source().sha256.as_str()
    );

    let cleared = with_groom.with_revised_authored_groom(None).unwrap();
    assert_eq!(cleared.revision(), 2);
    assert!(cleared.authored_groom().is_none());

    // A receipt whose recorded source pin was altered is rejected on apply.
    let mut forged_value = serde_json::to_value(&receipt).unwrap();
    forged_value["source_sha256"] = serde_json::json!("0".repeat(64));
    let forged: CharacterGroomReceipt = serde_json::from_value(forged_value).unwrap();
    assert!(matches!(
        with_groom.with_revised_authored_groom(Some(forged)),
        Err(CharacterDocumentError::SourceChanged)
    ));
    // A structurally malformed receipt is rejected too.
    let mut malformed_value = serde_json::to_value(&receipt).unwrap();
    malformed_value["binding"]["sha256"] = serde_json::json!("zz");
    let malformed: CharacterGroomReceipt = serde_json::from_value(malformed_value).unwrap();
    assert!(matches!(
        with_groom.with_revised_authored_groom(Some(malformed)),
        Err(CharacterDocumentError::Groom(_))
    ));

    // A previously recorded receipt verifies the exact sidecar bytes when
    // decoded: a one-byte curve change is rejected without rewriting the doc.
    let mut changed_curves = curves.clone();
    *changed_curves.last_mut().unwrap() ^= 1;
    fs::write(&curves_file, &changed_curves).unwrap();
    assert!(matches!(
        with_groom.verified_authored_groom(&fixture.document, &source_bytes),
        Err(CharacterDocumentError::Groom(_))
    ));
    fs::write(&curves_file, &curves).unwrap();
    assert!(
        document
            .validated_authored_groom(&fixture.document, &binding_file, &curves_file)
            .is_ok()
    );

    // Sidecars outside the document folder are refused.
    let outside = fixture.root.join("outside.pgbind");
    fs::copy(&binding_file, &outside).unwrap();
    assert!(matches!(
        document.validated_authored_groom(&fixture.document, &outside, &curves_file),
        Err(CharacterDocumentError::Groom(_))
    ));

    // The source hash is verified too: changing the source GLB invalidates
    // validation against the old receipt.
    let mut changed_source = fs::read(&fixture.source).unwrap();
    let last = changed_source.len() - 1;
    changed_source[last] = b'b';
    assert_ne!(changed_source, fs::read(&fixture.source).unwrap());
    fs::write(&fixture.source, &changed_source).unwrap();
    assert!(matches!(
        document.validated_authored_groom(&fixture.document, &binding_file, &curves_file),
        Err(CharacterDocumentError::SourceChanged)
    ));
}

#[test]
fn program_groom_commands_are_revisioned_validated_and_survive_undo_redo_reopen() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let (binding_file, curves_file, _binding, _curves) = write_valid_groom(&fixture);
    let receipt = document
        .validated_authored_groom(&fixture.document, &binding_file, &curves_file)
        .unwrap();
    let mut program = SuperPersonaProgram::new_project("Groom command").unwrap();

    // No document: validation error, nothing recorded.
    let missing_doc = program
        .apply(
            0,
            SuperPersonaCommand::SetCharacterAuthoredGroom {
                groom: receipt.clone(),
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
            .authored_groom()
            .is_none()
    );

    let set = program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterAuthoredGroom {
                groom: receipt.clone(),
            },
            "user",
            Some("groom-set"),
        )
        .unwrap();
    assert_eq!(set.new_revision, 2);
    assert_eq!(set.changed_components, vec!["character".to_string()]);
    assert_eq!(program.character_revision(), Some(1));
    let posed = program.character_document().unwrap().clone();
    assert_eq!(posed.authored_groom(), Some(&receipt));
    let groom_digest = program.editable_digest().unwrap();
    assert_ne!(groom_digest, base_digest);
    let source_bytes = fs::read(&fixture.source).unwrap();
    assert_eq!(
        posed
            .verified_authored_groom(&fixture.document, &source_bytes)
            .unwrap()
            .unwrap()
            .curve_count(),
        1
    );

    // Same request id replays; stale expected revision is rejected atomically;
    // an identical receipt is an accepted no-change program revision.
    let after_set = program.snapshot().clone();
    assert_eq!(
        program
            .apply(
                1,
                SuperPersonaCommand::SetCharacterAuthoredGroom {
                    groom: receipt.clone(),
                },
                "another actor",
                Some("groom-set"),
            )
            .unwrap(),
        set
    );
    assert_eq!(program.snapshot(), &after_set);
    let stale = program
        .apply(
            1,
            SuperPersonaCommand::ClearCharacterAuthoredGroom,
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
    assert_eq!(program.snapshot(), &after_set);

    let identical = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterAuthoredGroom {
                groom: receipt.clone(),
            },
            "user",
            Some("groom-identical"),
        )
        .unwrap();
    assert_eq!(identical.new_revision, 3);
    assert!(identical.changed_components.is_empty());
    assert_eq!(program.character_revision(), Some(1));

    // Source-pin mismatch: structurally valid receipt for another source is
    // a typed determinism rejection, atomic and without consuming the request.
    let mut forged_value = serde_json::to_value(&receipt).unwrap();
    forged_value["source_sha256"] = serde_json::json!("f".repeat(64));
    let forged: CharacterGroomReceipt = serde_json::from_value(forged_value).unwrap();
    let before_forged = program.snapshot().clone();
    let forged_error = program
        .apply(
            3,
            SuperPersonaCommand::SetCharacterAuthoredGroom { groom: forged },
            "user",
            Some("groom-next"),
        )
        .unwrap_err();
    assert!(matches!(
        forged_error,
        SuperPersonaError::DeterminismMismatch(_)
    ));
    assert_eq!(program.snapshot(), &before_forged);
    assert_eq!(program.revision(), 3);
    assert_eq!(program.history().len(), 3);

    // The same request id still works for a valid clear.
    let clear = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterAuthoredGroom,
            "user",
            Some("groom-next"),
        )
        .unwrap();
    assert_eq!(clear.new_revision, 4);
    assert_eq!(clear.changed_components, vec!["character".to_string()]);
    assert_eq!(program.character_revision(), Some(2));
    assert!(
        program
            .character_document()
            .unwrap()
            .authored_groom()
            .is_none()
    );
    let cleared_digest = program.editable_digest().unwrap();
    assert_ne!(cleared_digest, groom_digest);

    // Undo/redo restores the previous document snapshot (receipt and its own
    // revision), and the digest returns to the exact earlier value.
    let undo_clear = program.undo(4).unwrap();
    assert_eq!(undo_clear.new_revision, 5);
    assert_eq!(program.editable_digest().unwrap(), groom_digest);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program.character_document().unwrap().authored_groom(),
        Some(&receipt)
    );
    let undo_set = program.undo(5).unwrap();
    assert_eq!(undo_set.new_revision, 6);
    // The content-identical set was its own accepted program revision, so
    // undo visits it too before reaching the state before the first set.
    assert_eq!(program.editable_digest().unwrap(), groom_digest);
    let undo_identical = program.undo(6).unwrap();
    assert_eq!(undo_identical.new_revision, 7);
    assert_eq!(program.editable_digest().unwrap(), base_digest);
    assert_eq!(program.character_revision(), Some(0));
    assert!(
        program
            .character_document()
            .unwrap()
            .authored_groom()
            .is_none()
    );
    let redo_set = program.redo(7).unwrap();
    assert_eq!(redo_set.new_revision, 8);
    assert_eq!(program.editable_digest().unwrap(), groom_digest);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program.character_document().unwrap().authored_groom(),
        Some(&receipt)
    );
    let redo_identical = program.redo(8).unwrap();
    assert_eq!(redo_identical.new_revision, 9);
    assert!(redo_identical.changed_components.is_empty());
    let redo_clear = program.redo(9).unwrap();
    assert_eq!(redo_clear.new_revision, 10);
    assert_eq!(program.editable_digest().unwrap(), cleared_digest);

    // Save at the cleared state, reopen, undo to the groom state and check the
    // persisted JSON pins the sidecars plus source digest.
    let dir = fixture.root.join("program_out");
    let saved = program.save(&dir).unwrap();
    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert!(
        reopened
            .character_document()
            .unwrap()
            .authored_groom()
            .is_none()
    );
    let undo_to_groom = reopened.undo(10).unwrap();
    assert_eq!(undo_to_groom.new_revision, 11);
    assert_eq!(reopened.editable_digest().unwrap(), groom_digest);
    let saved_groom = reopened.save(&dir).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved_groom).unwrap()).unwrap();
    assert_eq!(
        raw["character_document"]["authored_groom"]["binding"]["relative_path"],
        "Hair.pgbind"
    );
    assert_eq!(
        raw["character_document"]["authored_groom"]["curves"]["relative_path"],
        "Hair.pgdraw"
    );
    assert_eq!(
        raw["character_document"]["authored_groom"]["source_sha256"],
        document.source().sha256.as_str()
    );
    assert_eq!(raw["character_document"]["revision"], 1);
    assert_eq!(raw["revision"], 11);
    let reopened_again = SuperPersonaProgram::open(&saved_groom).unwrap();
    assert_eq!(
        reopened_again
            .character_document()
            .unwrap()
            .authored_groom(),
        Some(&receipt)
    );
}

#[test]
fn round43_groom_render_config_persists_and_survives_reopen() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let (binding_file, curves_file, _, _) = write_valid_groom(&fixture);
    let receipt = document
        .validated_authored_groom(&fixture.document, &binding_file, &curves_file)
        .unwrap();
    assert_eq!(*receipt.render_config(), GroomRenderConfig::default());
    assert_eq!(receipt.render_config().strand_lod_subdivisions, 2);
    assert!(!receipt.render_config().cards_enabled);
    assert!(!receipt.render_config().physics_enabled);

    // Persisted authored strand LOD + explicit authored-default placeholders.
    let config = GroomRenderConfig {
        strand_lod_subdivisions: 1,
        cards_enabled: false,
        physics_enabled: false,
        ..GroomRenderConfig::default()
    };
    let receipt = receipt.with_render_config(config).unwrap();
    let groom_doc = document
        .with_revised_authored_groom(Some(receipt.clone()))
        .unwrap();
    assert_eq!(groom_doc.authored_groom().unwrap().render_config().strand_lod_subdivisions, 1);

    // serde round-trip keeps the configuration.
    let json = serde_json::to_string(&groom_doc).unwrap();
    assert!(json.contains("\"render_config\""));
    let reparsed: CharacterDocument = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed, groom_doc);
    let reparsed_config = reparsed.authored_groom().unwrap().render_config();
    assert_eq!(reparsed_config.strand_lod_subdivisions, 1);
    assert!(!reparsed_config.cards_enabled && !reparsed_config.physics_enabled);

    // Legacy documents without render_config default to 2 subdivisions.
    let mut raw: serde_json::Value = serde_json::from_str(&json).unwrap();
    raw["authored_groom"].as_object_mut().unwrap().remove("render_config");
    let legacy: CharacterDocument = serde_json::from_value(raw).unwrap();
    assert_eq!(legacy.authored_groom().unwrap().render_config().strand_lod_subdivisions, 2);

    // Invalid strand LOD is rejected.
    let bad = GroomRenderConfig { strand_lod_subdivisions: 5, ..GroomRenderConfig::default() };
    assert!(receipt.clone().with_render_config(bad).is_err());

    // Save + reopen through the program keeps the persisted configuration.
    let mut program = SuperPersonaProgram::new_project("Round 43 groom render config").unwrap();
    program
        .apply(0, attach(groom_doc.clone()), "user", Some("attach"))
        .unwrap();
    let dir = fixture.root.join("round43_program_out");
    let saved = program.save(&dir).unwrap();
    let reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.character_document().unwrap(), &groom_doc);
    let reopened_config = reopened
        .character_document()
        .unwrap()
        .authored_groom()
        .unwrap()
        .render_config();
    assert_eq!(reopened_config.strand_lod_subdivisions, 1);
    assert_eq!(reopened_config.cards_enabled, false);
    assert_eq!(reopened_config.physics_enabled, false);
}

#[test]
fn round62_cards_receipt_and_physics_defaults_survive_reopen() {
    let fixture = Fixture::new();
    let document = fixture.create();
    let (binding_file, curves_file, _, _) = write_valid_groom(&fixture);
    let receipt = document
        .validated_authored_groom(&fixture.document, &binding_file, &curves_file)
        .unwrap();
    assert!(receipt.cards().is_none());
    // Authored physics defaults (no simulation claim).
    let rc = receipt.render_config();
    assert_eq!(rc.physics_damping, 0.1);
    assert_eq!(rc.physics_collision_radius_m, 0.01);
    assert_eq!(rc.physics_gravity_scale, 1.0);
    assert!(!rc.physics_enabled);

    let cards = GroomCardsReceipt {
        quad_count: 715,
        atlas_cols: 4,
        atlas_rows: 4,
        geometry_sha256: "a".repeat(64),
        atlas_sha256: Some("b".repeat(64)),
        atlas_width: 1024,
        atlas_height: 1024,
        provenance: "strand_to_card_baker_derived".to_string(),
        guide_source_ids: vec![60025, 60026, 60027],
        guide_source_id_basis: "pgdraw_source_id_identity_cpp_guide_flag".to_string(),
        card_melanin: Some(0.55),
        atlas_provenance: "strand_derived_follower_spread_v1".to_string(),
        atlas_dilation_radius: 20,
        card_width_mm: 3.0,
        card_redness: Some(0.6),
        physics_state: Some(super_persona::GroomCardsPhysicsState {
            solver: "persona_hair_ftl_xpbd_gpu".into(), steps: 2, dt_seconds: 1.0 / 60.0,
            strand_count: 16, particle_count: 288, state_sha256: "c".repeat(64),
            initial_state_sha256: "d".repeat(64), finite: true, state_changed: true,
            state_file: "Tina.g5-cards.xpbd-state.bin".into(), reopened_step_sha256: String::new(),
        }),
    };
    let receipt = receipt.with_cards(Some(cards.clone())).unwrap();
    assert_eq!(receipt.cards(), Some(&cards));
    let config = GroomRenderConfig {
        strand_lod_subdivisions: 1,
        cards_enabled: true,
        physics_enabled: false,
        physics_damping: 0.25,
        physics_collision_radius_m: 0.02,
        physics_gravity_scale: 0.5,
    };
    let receipt = receipt.with_render_config(config).unwrap();
    let groom_doc = document.with_revised_authored_groom(Some(receipt)).unwrap();

    let json = serde_json::to_string(&groom_doc).unwrap();
    let reparsed: CharacterDocument = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed, groom_doc);
    let rc = reparsed.authored_groom().unwrap();
    assert_eq!(rc.cards(), Some(&cards));
    assert_eq!(rc.cards().unwrap().guide_source_ids, vec![60025, 60026, 60027]);
    assert_eq!(rc.cards().unwrap().guide_source_id_basis, "pgdraw_source_id_identity_cpp_guide_flag");
    assert_eq!(rc.cards().unwrap().card_melanin, Some(0.55));
    assert_eq!(rc.cards().unwrap().atlas_provenance, "strand_derived_follower_spread_v1");
    assert_eq!(rc.cards().unwrap().atlas_dilation_radius, 20);
    assert_eq!(rc.cards().unwrap().card_width_mm, 3.0);
    assert_eq!(rc.cards().unwrap().card_redness, Some(0.6));
    assert_eq!(rc.render_config().physics_damping, 0.25);
    assert_eq!(rc.render_config().physics_collision_radius_m, 0.02);
    assert_eq!(rc.render_config().physics_gravity_scale, 0.5);
    assert!(rc.render_config().cards_enabled);

    // Legacy JSON with no cards field deserializes to None; missing physics
    // fields fall back to their defaults.
    let mut raw: serde_json::Value = serde_json::from_str(&json).unwrap();
    raw["authored_groom"].as_object_mut().unwrap().remove("cards");
    let legacy: CharacterDocument = serde_json::from_value(raw).unwrap();
    assert!(legacy.authored_groom().unwrap().cards().is_none());

    // Wrong provenance is rejected.
    let bad = GroomCardsReceipt { provenance: "source_recovered".into(), ..cards.clone() };
    assert!(legacy.authored_groom().unwrap().clone().with_cards(Some(bad)).is_err());

    // Save + reopen via the program keeps the cards + physics config.
    let mut program = SuperPersonaProgram::new_project("Round 62 cards").unwrap();
    program.apply(0, attach(groom_doc.clone()), "user", Some("attach")).unwrap();
    let dir = fixture.root.join("round62_program_out");
    let saved = program.save(&dir).unwrap();
    let reopened = SuperPersonaProgram::open(&saved).unwrap();
    let rc = reopened.character_document().unwrap().authored_groom().unwrap();
    assert_eq!(rc.cards(), Some(&cards));
    assert_eq!(rc.render_config().physics_damping, 0.25);
}
