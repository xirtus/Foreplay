// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 31 animation family: validated receipts for named glTF animations of
//! the document's source GLB, with revisioned set/clear program commands.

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
            "persona-animation-command-test-{}-{id}",
            std::process::id()
        ));
        let project = root.join("project");
        let source = project.join("Assets/Hero GLB.glb");
        let document = project.join("Hero.persona.json");
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(source.parent().unwrap()).unwrap();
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

/// Minimal source GLB with animation entries covering two valid clips and
/// several invalid/ambiguous names.
fn animation_source() -> serde_json::Value {
    serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Root"}],
        "accessors": [
            {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
            {"componentType": 5126, "count": 2, "type": "VEC3"},
            {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [0.5]},
            {"componentType": 5126, "count": 2, "type": "VEC4"},
            {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [0.25]}
        ],
        "animations": [
            {
                "name": "Walk",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
            },
            {
                "name": "Wave",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
                "samplers": [{"input": 2, "output": 3}]
            },
            {
                "name": "Dup",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
                "samplers": [{"input": 4, "output": 1}]
            },
            {
                "name": "Dup",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
                "samplers": [{"input": 4, "output": 1}]
            },
            {
                "name": "Broken",
                "channels": [{"sampler": 9, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1}]
            },
            {
                "name": "Empty",
                "channels": [],
                "samplers": []
            }
        ]
    })
}

fn fixture_with_animation() -> Fixture {
    let fixture = Fixture::new();
    fs::write(
        &fixture.source,
        glb(&serde_json::to_vec(&animation_source()).unwrap()),
    )
    .unwrap();
    fixture
}

fn attach(document: CharacterDocument) -> SuperPersonaCommand {
    SuperPersonaCommand::AttachCharacterDocument { document }
}

#[test]
fn validated_animation_clip_pins_source_and_clip_definition_and_roundtrips() {
    let fixture = fixture_with_animation();
    let document = fixture.create();
    assert!(document.animation_clips().is_empty());
    let raw: serde_json::Value =
        serde_json::from_slice(&fs::read(&fixture.document).unwrap()).unwrap();
    assert!(raw.get("animations").is_none());

    let walk = document
        .validated_animation_clip(&fixture.document, "Walk")
        .unwrap();
    assert_eq!(walk.clip_name, "Walk");
    assert_eq!(walk.channels, 1);
    assert_eq!(walk.samplers, 1);
    assert_eq!(walk.source_sha256, document.source().sha256);
    assert_eq!(walk.source_bytes, document.source().bytes);
    assert_eq!(walk.clip_sha256.len(), 64);
    assert!(
        walk.clip_sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    );
    let wave = document
        .validated_animation_clip(&fixture.document, "Wave")
        .unwrap();
    assert_ne!(walk.clip_sha256, wave.clip_sha256);
    // Validation alone does not change the document.
    assert_eq!(document.revision(), 0);
    assert!(document.animation_clips().is_empty());

    let with_walk = document.with_revised_animation_clip(walk.clone()).unwrap();
    assert_eq!(with_walk.revision(), 1);
    assert_eq!(with_walk.animation_clip("Walk"), Some(&walk));
    assert_eq!(
        with_walk.with_revised_animation_clip(walk.clone()).unwrap(),
        with_walk
    );
    with_walk
        .verify_animation_clip(&fixture.document, &walk)
        .unwrap();

    let both = with_walk.with_revised_animation_clip(wave.clone()).unwrap();
    assert_eq!(both.revision(), 2);
    assert_eq!(both.animation_clips().len(), 2);
    let only_wave = both.with_removed_animation_clip("Walk").unwrap();
    assert_eq!(only_wave.revision(), 3);
    assert!(only_wave.animation_clip("Walk").is_none());
    assert_eq!(only_wave.animation_clips().len(), 1);
    assert!(matches!(
        only_wave.with_removed_animation_clip("Walk"),
        Err(CharacterDocumentError::Animation(_))
    ));

    // JSON roundtrip carries the clip map; validate_in_memory checks the
    // source binding and structure.
    let raw: serde_json::Value = serde_json::to_value(&both).unwrap();
    assert_eq!(raw["animations"]["Walk"]["clip_name"], "Walk");
    assert_eq!(
        raw["animations"]["Walk"]["source_sha256"],
        walk.source_sha256
    );
    let reparsed: CharacterDocument =
        serde_json::from_str(&serde_json::to_string(&both).unwrap()).unwrap();
    reparsed.validate_in_memory().unwrap();
    assert_eq!(reparsed, both);
    let mut mismatched: serde_json::Value = serde_json::to_value(&both).unwrap();
    let entry = mismatched["animations"]
        .as_object_mut()
        .unwrap()
        .remove("Walk")
        .unwrap();
    mismatched["animations"]
        .as_object_mut()
        .unwrap()
        .insert("Other".to_string(), entry);
    let mismatched: CharacterDocument = serde_json::from_value(mismatched).unwrap();
    assert!(matches!(
        mismatched.validate_in_memory(),
        Err(CharacterDocumentError::Animation(_))
    ));

    // Invalid / ambiguous / structurally broken animations are rejected.
    for name in ["Nope", "Dup", "Broken", "Empty"] {
        assert!(
            matches!(
                document.validated_animation_clip(&fixture.document, name),
                Err(CharacterDocumentError::Animation(_))
            ),
            "expected animation error for '{name}'"
        );
    }
    let mut bad_count = walk.clone();
    bad_count.channels = 0;
    assert!(matches!(
        both.with_revised_animation_clip(bad_count),
        Err(CharacterDocumentError::Animation(_))
    ));
    let mut foreign = walk.clone();
    foreign.source_sha256 = "0".repeat(64);
    assert!(matches!(
        both.with_revised_animation_clip(foreign),
        Err(CharacterDocumentError::SourceChanged)
    ));

    // A changed source GLB no longer verifies against the recorded receipt.
    let original = fs::read(&fixture.source).unwrap();
    let mut changed = original.clone();
    let last = changed.len() - 1;
    changed[last] = b'x';
    fs::write(&fixture.source, &changed).unwrap();
    assert!(matches!(
        document.verify_animation_clip(&fixture.document, &walk),
        Err(CharacterDocumentError::SourceChanged)
    ));
    assert!(matches!(
        document.validated_animation_clip(&fixture.document, "Walk"),
        Err(CharacterDocumentError::SourceChanged)
    ));
    fs::write(&fixture.source, original).unwrap();
    document
        .verify_animation_clip(&fixture.document, &walk)
        .unwrap();
}

#[test]
fn program_animation_commands_are_revisioned_atomic_and_survive_reopen() {
    let fixture = fixture_with_animation();
    let document = fixture.create();
    let walk = document
        .validated_animation_clip(&fixture.document, "Walk")
        .unwrap();
    let wave = document
        .validated_animation_clip(&fixture.document, "Wave")
        .unwrap();
    let mut program = SuperPersonaProgram::new_project("Animation clips").unwrap();

    // No document: validation error, nothing recorded.
    let missing_doc = program
        .apply(
            0,
            SuperPersonaCommand::SetCharacterAnimationClip { clip: walk.clone() },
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
            .animation_clips()
            .is_empty()
    );

    let set_walk = program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterAnimationClip { clip: walk.clone() },
            "user",
            Some("clip-walk"),
        )
        .unwrap();
    assert_eq!(set_walk.new_revision, 2);
    assert_eq!(set_walk.changed_components, vec!["character".to_string()]);
    assert_eq!(program.character_revision(), Some(1));
    assert_eq!(
        program.character_document().unwrap().animation_clip("Walk"),
        Some(&walk)
    );
    let walk_digest = program.editable_digest().unwrap();
    assert_ne!(walk_digest, base_digest);

    // Same request id replays; stale revision is rejected atomically.
    let after_walk = program.snapshot().clone();
    assert_eq!(
        program
            .apply(
                1,
                SuperPersonaCommand::SetCharacterAnimationClip { clip: walk.clone() },
                "another actor",
                Some("clip-walk"),
            )
            .unwrap(),
        set_walk
    );
    assert_eq!(program.snapshot(), &after_walk);
    let stale = program
        .apply(
            1,
            SuperPersonaCommand::ClearCharacterAnimationClip {
                clip_name: "Walk".into(),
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
    assert_eq!(program.snapshot(), &after_walk);

    // Rejected command: source-pin mismatch -> typed determinism error;
    // malformed structure -> Validation. Both atomic and request id reusable.
    let mut foreign = walk.clone();
    foreign.source_sha256 = "f".repeat(64);
    let before_bad = program.snapshot().clone();
    let source_error = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterAnimationClip { clip: foreign },
            "user",
            Some("clip-next"),
        )
        .unwrap_err();
    assert!(matches!(
        source_error,
        SuperPersonaError::DeterminismMismatch(_)
    ));
    assert_eq!(program.snapshot(), &before_bad);
    let mut bad_structure = walk.clone();
    bad_structure.samplers = 0;
    let validation_error = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterAnimationClip {
                clip: bad_structure,
            },
            "user",
            Some("clip-next"),
        )
        .unwrap_err();
    assert!(matches!(validation_error, SuperPersonaError::Validation(_)));
    assert_eq!(program.snapshot(), &before_bad);
    assert_eq!(program.revision(), 2);
    assert_eq!(program.history().len(), 2);

    let set_wave = program
        .apply(
            2,
            SuperPersonaCommand::SetCharacterAnimationClip { clip: wave.clone() },
            "user",
            Some("clip-next"),
        )
        .unwrap();
    assert_eq!(set_wave.new_revision, 3);
    assert_eq!(program.character_revision(), Some(2));
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .animation_clips()
            .len(),
        2
    );
    let both_digest = program.editable_digest().unwrap();

    // Clearing an unknown clip is a validation error, not a silent no-op.
    let before_unknown = program.snapshot().clone();
    let unknown = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterAnimationClip {
                clip_name: "Missing".into(),
            },
            "user",
            None,
        )
        .unwrap_err();
    assert!(matches!(unknown, SuperPersonaError::Validation(_)));
    assert!(unknown.to_string().contains("not attached"));
    assert_eq!(program.snapshot(), &before_unknown);

    let clear_walk = program
        .apply(
            3,
            SuperPersonaCommand::ClearCharacterAnimationClip {
                clip_name: "Walk".into(),
            },
            "user",
            Some("clip-clear"),
        )
        .unwrap();
    assert_eq!(clear_walk.new_revision, 4);
    assert_eq!(program.character_revision(), Some(3));
    assert!(
        program
            .character_document()
            .unwrap()
            .animation_clip("Walk")
            .is_none()
    );
    assert_eq!(
        program
            .character_document()
            .unwrap()
            .animation_clips()
            .len(),
        1
    );
    let cleared_digest = program.editable_digest().unwrap();
    assert_ne!(cleared_digest, both_digest);

    // Undo/redo restores exact earlier document snapshots and digests.
    let undo_clear = program.undo(4).unwrap();
    assert_eq!(undo_clear.new_revision, 5);
    assert_eq!(program.editable_digest().unwrap(), both_digest);
    assert_eq!(program.character_revision(), Some(2));
    assert_eq!(
        program.character_document().unwrap().animation_clip("Walk"),
        Some(&walk)
    );
    let undo_wave = program.undo(5).unwrap();
    assert_eq!(undo_wave.new_revision, 6);
    assert_eq!(program.editable_digest().unwrap(), walk_digest);
    assert_eq!(program.character_revision(), Some(1));
    let undo_walk = program.undo(6).unwrap();
    assert_eq!(undo_walk.new_revision, 7);
    assert_eq!(program.editable_digest().unwrap(), base_digest);
    assert_eq!(program.character_revision(), Some(0));
    assert!(
        program
            .character_document()
            .unwrap()
            .animation_clips()
            .is_empty()
    );
    let redo_walk = program.redo(7).unwrap();
    assert_eq!(redo_walk.new_revision, 8);
    assert_eq!(program.editable_digest().unwrap(), walk_digest);
    let redo_wave = program.redo(8).unwrap();
    assert_eq!(redo_wave.new_revision, 9);
    assert_eq!(program.editable_digest().unwrap(), both_digest);
    let redo_clear = program.redo(9).unwrap();
    assert_eq!(redo_clear.new_revision, 10);
    assert_eq!(program.editable_digest().unwrap(), cleared_digest);

    // Save/reopen at the cleared state, undo back to both clips, verify JSON.
    let dir = fixture.root.join("program_out");
    let saved = program.save(&dir).unwrap();
    let mut reopened = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(reopened.snapshot(), program.snapshot());
    assert_eq!(
        reopened
            .character_document()
            .unwrap()
            .animation_clips()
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
        raw["character_document"]["animations"]["Walk"]["clip_name"],
        "Walk"
    );
    assert_eq!(
        raw["character_document"]["animations"]["Walk"]["clip_sha256"],
        walk.clip_sha256.as_str()
    );
    assert_eq!(
        raw["character_document"]["animations"]["Walk"]["source_sha256"],
        walk.source_sha256.as_str()
    );
    assert_eq!(
        raw["character_document"]["animations"]["Wave"]["samplers"],
        1
    );
    assert_eq!(raw["character_document"]["revision"], 2);
    assert_eq!(raw["revision"], 11);
    let reopened_again = SuperPersonaProgram::open(&saved_both).unwrap();
    let doc = reopened_again.character_document().unwrap();
    assert_eq!(doc.animation_clip("Walk"), Some(&walk));
    assert_eq!(doc.animation_clip("Wave"), Some(&wave));
    doc.verify_animation_clip(&fixture.document, &walk).unwrap();
    doc.verify_animation_clip(&fixture.document, &wave).unwrap();
}
