// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Schema-version and canonical-JSON goldens for the two Super Persona
//! documents. `v1` is the first published version, so there is no earlier
//! version to migrate: unknown versions are refused explicitly rather than
//! being rewritten, and additive optional `v1` fields are defaulted.

use serde_json::json;
use sha2::{Digest, Sha256};
use super_persona::{
    CHARACTER_DOCUMENT_SCHEMA, SUPER_PERSONA_PROJECT_SCHEMA, SuperPersonaError,
    SuperPersonaProgram, SuperPersonaProject,
};

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn schema_version_tags_are_a_v1_golden() {
    assert_eq!(SUPER_PERSONA_PROJECT_SCHEMA, "foreplay.super-persona/1");
    assert_eq!(CHARACTER_DOCUMENT_SCHEMA, "foreplay.persona.character/1");
}

#[test]
fn project_roundtrip_is_byte_stable_and_digest_golden() {
    let program = SuperPersonaProgram::new_project("G0 schema golden").unwrap();
    let project = program.snapshot();
    let json = project.to_json_pretty().unwrap();
    let reparsed = SuperPersonaProject::from_json_str(&json).unwrap();
    assert_eq!(&reparsed, project);
    assert_eq!(reparsed.to_json_pretty().unwrap(), json);
    assert!(json.contains("\"schema\": \"foreplay.super-persona/1\""));
    assert_eq!(
        sha256_hex(json.as_bytes()),
        "6885a383cccddbd2c1857d7b160cdfe4512d60af8ff1af02d9c322fa53943679"
    );
}

#[test]
fn project_unknown_schema_version_is_refused_not_migrated() {
    let program = SuperPersonaProgram::new_project("G0 schema rejection").unwrap();
    let json = program.snapshot().to_json_pretty().unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();

    for bad in [
        "foreplay.super-persona/2",
        "foreplay.super-persona/0",
        "foreplay.super-persona/999",
        "foreplay.something-else/1",
    ] {
        value["schema"] = json!(bad);
        match SuperPersonaProject::from_json_str(&value.to_string()).unwrap_err() {
            SuperPersonaError::UnsupportedSchema { found, expected } => {
                assert_eq!(found, bad);
                assert_eq!(expected, SUPER_PERSONA_PROJECT_SCHEMA);
            }
            other => panic!("expected UnsupportedSchema for {bad}, got {other:?}"),
        }
    }
}

#[test]
fn project_v1_optional_fields_use_defaults_without_a_version_bump() {
    let program = SuperPersonaProgram::new_project("G0 schema compat").unwrap();
    let project = program.snapshot();
    let mut value: serde_json::Value =
        serde_json::from_str(&project.to_json_pretty().unwrap()).unwrap();
    value.as_object_mut().unwrap().remove("edit_log");
    value.as_object_mut().unwrap().remove("warnings");

    let legacy = SuperPersonaProject::from_json_str(&value.to_string())
        .expect("additive optional v1 fields must reopen with defaults");
    assert_eq!(&legacy, project);
    assert_eq!(legacy.edit_log.commands.len(), 0);
    assert!(legacy.warnings.is_empty());
}
