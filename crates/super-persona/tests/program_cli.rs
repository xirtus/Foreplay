// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end `super-persona program-*` CLI checks against saved project JSON.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::provider_jobs::{
    CostEstimate, Operation, Provider, ProviderJobLedger, ProviderJobState, ProviderRequest,
};
use serde_json::Value;
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance,
    SuperPersonaIdentitySculpt, SuperPersonaProgram,
};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "super-persona-cli-test-{}-{label}-{}",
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

fn strings(args: &[&str]) -> Vec<String> {
    args.iter()
        .map(|argument| (*argument).to_string())
        .collect()
}

fn cli(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_super-persona"))
        .args(args)
        .output()
        .unwrap()
}

fn succeed_json(args: &[String]) -> Value {
    let output = cli(args);
    assert!(
        output.status.success(),
        "CLI failed: {}\nstdout: {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn save_new_program(directory: &Path, title: &str) -> PathBuf {
    let path = directory.join("super-persona.project.json");
    SuperPersonaProgram::new_project(title)
        .unwrap()
        .save(&path)
        .unwrap();
    path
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

fn decode_hex_digest(hex: &str) -> Vec<u8> {
    assert!(hex.len() % 2 == 0, "even-length hex digest");
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("hex digest digit"))
        .collect()
}

fn write_valid_authored_groom(document_path: &Path) {
    let document = CharacterDocument::open(document_path).expect("open document for groom");
    let digest = decode_hex_digest(&document.source().sha256);
    let mut binding = b"PGBIND01".to_vec();
    binding.extend_from_slice(&digest);
    for word in [3_u32, 1, 0, 1, 2] {
        binding.extend_from_slice(&word.to_le_bytes());
    }
    for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
        binding.extend_from_slice(&value.to_le_bytes());
    }
    let mut curves = b"PGDRAW01".to_vec();
    curves.extend_from_slice(&digest);
    for word in [1_u32, 3, 0, 2, 0, 1, 2] {
        curves.extend_from_slice(&word.to_le_bytes());
    }
    for value in [
        0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.00003,
        0.0, 0.0, 0.08, 0.00002,
    ] {
        curves.extend_from_slice(&value.to_le_bytes());
    }
    let directory = document_path.parent().expect("document parent");
    fs::write(directory.join("Hair.pgbind"), binding).expect("write binding");
    fs::write(directory.join("Hair.pgdraw"), curves).expect("write curves");
}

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

#[test]
fn program_show_set_title_json_receipt_and_cli_errors() {
    let temp = TempDir::new("title");
    let path = save_new_program(&temp.path, "Draft");
    let path_str = path.to_str().unwrap();

    let shown = succeed_json(&strings(&["program-show", path_str, "--json"]));
    assert_eq!(shown["revision"].as_u64(), Some(0));
    assert_eq!(shown["title"], "Draft");
    assert!(shown["look"].is_null());
    assert!(shown["body_controls"].is_null());
    assert_eq!(shown["body_control_override_count"].as_u64(), Some(0));
    assert!(shown["character_document"].is_null());
    assert_eq!(shown["history_len"].as_u64(), Some(0));

    let output = cli(&strings(&["program-show", path_str]));
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("revision: 0\n"));
    assert!(text.contains("title: Draft\n"));
    assert!(text.contains("body_controls: null\n"));

    let set = succeed_json(&strings(&[
        "program-set-title",
        path_str,
        "0",
        "Renamed by CLI",
        "--json",
        "--actor",
        "tester",
        "--request-id",
        "title-edit-1",
    ]));
    assert_eq!(set["command"], "program-set-title");
    assert_eq!(set["receipt"]["new_revision"].as_u64(), Some(1));
    assert_eq!(set["receipt"]["actor"], "tester");
    assert_eq!(set["receipt"]["request_id"], "title-edit-1");
    assert_eq!(set["receipt"]["changed_components"][0], "title");
    assert_eq!(set["program"]["revision"].as_u64(), Some(1));
    assert_eq!(set["program"]["title"], "Renamed by CLI");
    assert_eq!(set["program"]["history_len"].as_u64(), Some(1));

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 1);
    assert_eq!(reopened.title(), "Renamed by CLI");

    // Same command + same request id returns the original receipt and does not
    // create another revision, even though expected=0 is now stale.
    let replay = succeed_json(&strings(&[
        "program-set-title",
        path_str,
        "0",
        "Renamed by CLI",
        "--json",
        "--actor",
        "tester",
        "--request-id",
        "title-edit-1",
    ]));
    assert_eq!(replay["receipt"], set["receipt"]);
    assert_eq!(replay["program"]["revision"].as_u64(), Some(1));
    assert_eq!(SuperPersonaProgram::open(&path).unwrap().revision(), 1);

    let bytes_before = fs::read(&path).unwrap();
    let stale = cli(&strings(&[
        "program-set-title",
        path_str,
        "0",
        "Must not apply",
        "--json",
        "--request-id",
        "title-edit-2",
    ]));
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("stale revision"));
    assert_eq!(fs::read(&path).unwrap(), bytes_before);
    assert_eq!(
        SuperPersonaProgram::open(&path).unwrap().title(),
        "Renamed by CLI"
    );
}

#[test]
fn program_body_control_cli_roundtrip_map_state_and_undo() {
    let temp = TempDir::new("body");
    let path = save_new_program(&temp.path, "Body CLI");
    let path_str = path.to_str().unwrap();

    let first = succeed_json(&strings(&[
        "program-set-body-control",
        path_str,
        "0",
        "proportions.height",
        "7.5",
        "--json",
    ]));
    assert_eq!(first["command"], "program-set-body-control");
    assert_eq!(first["receipt"]["new_revision"].as_u64(), Some(1));
    assert_eq!(
        first["program"]["body_controls"]["values"]["proportions.height"].as_f64(),
        Some(7.5)
    );
    assert_eq!(
        first["program"]["body_control_override_count"].as_u64(),
        Some(1)
    );

    let map_state = succeed_json(&strings(&[
        "program-set-body-controls",
        path_str,
        "1",
        r#"{"proportions.height":3.0,"breast.left.projection":4.5}"#,
        "--json",
    ]));
    assert_eq!(map_state["receipt"]["new_revision"].as_u64(), Some(2));
    let values = &map_state["program"]["body_controls"]["values"];
    assert_eq!(values["proportions.height"].as_f64(), Some(3.0));
    assert_eq!(values["breast.left.projection"].as_f64(), Some(4.5));
    assert_eq!(
        values["breast.right.projection"].as_f64(),
        Some(4.5),
        "default linked symmetry mirrors the bilateral edit"
    );

    // The serialized BodyControlState form is accepted too.
    let mut serialized = map_state["program"]["body_controls"].clone();
    serialized["values"]["proportions.height"] = serde_json::json!(1.0);
    let serialized_text = serde_json::to_string(&serialized).unwrap();
    let state_update = succeed_json(&strings(&[
        "program-set-body-controls",
        path_str,
        "2",
        &serialized_text,
        "--json",
    ]));
    assert_eq!(state_update["receipt"]["new_revision"].as_u64(), Some(3));
    assert_eq!(
        state_update["program"]["body_controls"]["values"]["proportions.height"].as_f64(),
        Some(1.0)
    );

    let undo = succeed_json(&strings(&["program-undo", path_str, "3", "--json"]));
    assert_eq!(undo["command"], "program-undo");
    assert_eq!(undo["receipt"]["new_revision"].as_u64(), Some(4));
    assert_eq!(
        undo["program"]["body_controls"]["values"]["proportions.height"].as_f64(),
        Some(3.0)
    );
    assert_eq!(
        undo["program"]["body_controls"]["values"]["breast.left.projection"].as_f64(),
        Some(4.5)
    );

    let before_invalid = fs::read(&path).unwrap();
    let invalid = cli(&strings(&[
        "program-set-body-control",
        path_str,
        "4",
        "proportions.height",
        "99",
        "--json",
    ]));
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("invalid body control"));
    assert_eq!(fs::read(&path).unwrap(), before_invalid);
    assert_eq!(SuperPersonaProgram::open(&path).unwrap().revision(), 4);
}

#[test]
fn program_character_cli_attach_set_controls_and_undo() {
    let temp = TempDir::new("character");
    let character_dir = temp.path.join("character");
    fs::create_dir_all(&character_dir).unwrap();
    let glb_path = character_dir.join("Hero.glb");
    fs::write(
        &glb_path,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"cli"}}"#),
    )
    .unwrap();
    let document_path = character_dir.join("Hero.persona.json");
    CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "CLI character".into(),
        },
    )
    .unwrap();

    let path = save_new_program(&temp.path, "Character CLI");
    let path_str = path.to_str().unwrap();
    let document_path_str = document_path.to_str().unwrap();

    let attached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "0",
        document_path_str,
        "--json",
    ]));
    assert_eq!(attached["receipt"]["new_revision"].as_u64(), Some(1));
    assert_eq!(
        attached["program"]["character_document"]["revision"].as_u64(),
        Some(0)
    );
    assert_eq!(
        attached["program"]["character_document"]["controls"]
            .as_object()
            .unwrap()
            .len(),
        0
    );

    let set = succeed_json(&strings(&[
        "program-set-character-controls",
        path_str,
        "1",
        r#"{"face/blink_both":0.5}"#,
        "--json",
    ]));
    assert_eq!(set["receipt"]["new_revision"].as_u64(), Some(2));
    assert_eq!(
        set["program"]["character_document"]["controls"]["face/blink_both"].as_f64(),
        Some(0.5)
    );
    assert_eq!(
        set["program"]["character_document"]["revision"].as_u64(),
        Some(1)
    );

    let undo = succeed_json(&strings(&["program-undo", path_str, "2", "--json"]));
    assert_eq!(undo["receipt"]["new_revision"].as_u64(), Some(3));
    assert_eq!(
        undo["program"]["character_document"]["controls"]
            .as_object()
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        undo["program"]["character_document"]["revision"].as_u64(),
        Some(0)
    );
}

#[test]
fn program_full_command_family_cli_roundtrip() {
    let temp = TempDir::new("full-family");
    let character_dir = temp.path.join("character");
    fs::create_dir_all(&character_dir).unwrap();
    let glb_path = character_dir.join("Hero.glb");
    fs::write(
        &glb_path,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"cli"}}"#),
    )
    .unwrap();
    let document_path = character_dir.join("Hero.persona.json");
    CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "CLI full family character".into(),
        },
    )
    .unwrap();

    let path = save_new_program(&temp.path, "Full CLI family");
    let path_str = path.to_str().unwrap();
    let document_str = document_path.to_str().unwrap();

    let attached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "0",
        document_str,
        "--json",
    ]));
    assert_eq!(attached["receipt"]["new_revision"].as_u64(), Some(1));

    let controls = succeed_json(&strings(&[
        "program-set-character-controls",
        path_str,
        "1",
        r#"{"face/blink_both":0.5}"#,
        "--json",
    ]));
    assert_eq!(controls["receipt"]["new_revision"].as_u64(), Some(2));

    let cleared_character = succeed_json(&strings(&[
        "program-clear-character-document",
        path_str,
        "2",
        "--json",
    ]));
    assert_eq!(
        cleared_character["command"],
        "program-clear-character-document"
    );
    assert_eq!(
        cleared_character["receipt"]["new_revision"].as_u64(),
        Some(3)
    );
    assert!(cleared_character["program"]["character_document"].is_null());

    let reattached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "3",
        document_str,
        "--json",
    ]));
    assert_eq!(reattached["receipt"]["new_revision"].as_u64(), Some(4));

    let body = succeed_json(&strings(&[
        "program-set-body-control",
        path_str,
        "4",
        "proportions.height",
        "7.5",
        "--json",
        "--actor",
        "cli-body",
        "--request-id",
        "body-single-1",
    ]));
    assert_eq!(body["receipt"]["new_revision"].as_u64(), Some(5));
    assert_eq!(
        body["program"]["body_controls"]["values"]["proportions.height"].as_f64(),
        Some(7.5)
    );

    let published_body = succeed_json(&strings(&[
        "program-publish-body-controls-to-character-document",
        path_str,
        "5",
        "--json",
    ]));
    assert_eq!(
        published_body["command"],
        "program-publish-body-controls-to-character-document"
    );
    assert_eq!(published_body["receipt"]["new_revision"].as_u64(), Some(6));
    assert_eq!(
        published_body["receipt"]["changed_components"][0],
        "character"
    );
    assert_eq!(
        published_body["program"]["character_document"]["body_controls"]["values"]
            ["proportions.height"]
            .as_f64(),
        Some(7.5)
    );
    assert_eq!(
        published_body["program"]["character_document"]["revision"].as_u64(),
        Some(1)
    );
    assert_eq!(
        published_body["program"]["body_controls"]["values"]["proportions.height"].as_f64(),
        Some(7.5)
    );

    let reset_body = succeed_json(&strings(&[
        "program-reset-body-controls",
        path_str,
        "6",
        "--json",
    ]));
    assert_eq!(reset_body["command"], "program-reset-body-controls");
    assert_eq!(reset_body["receipt"]["new_revision"].as_u64(), Some(7));
    assert_eq!(
        reset_body["program"]["body_control_override_count"].as_u64(),
        Some(0)
    );
    assert!(reset_body["program"]["body_controls"].is_object());
    assert_eq!(
        reset_body["program"]["character_document"]["body_controls"]["values"]
            ["proportions.height"]
            .as_f64(),
        Some(7.5)
    );

    let cleared_body = succeed_json(&strings(&[
        "program-clear-body-controls",
        path_str,
        "7",
        "--json",
    ]));
    assert_eq!(cleared_body["command"], "program-clear-body-controls");
    assert_eq!(cleared_body["receipt"]["new_revision"].as_u64(), Some(8));
    assert!(cleared_body["program"]["body_controls"].is_null());

    let before_failed_publish = fs::read(&path).unwrap();
    let failed_body_publish = cli(&strings(&[
        "program-publish-body-controls-to-character-document",
        path_str,
        "8",
        "--json",
    ]));
    assert!(!failed_body_publish.status.success());
    assert!(
        String::from_utf8_lossy(&failed_body_publish.stderr)
            .contains("no body controls are attached")
    );
    assert_eq!(fs::read(&path).unwrap(), before_failed_publish);

    let macro_set = succeed_json(&strings(&[
        "program-set-humanoit-macro",
        path_str,
        "8",
        r#"{"frame":40.0}"#,
        "--json",
        "--actor",
        "macro-cli",
        "--request-id",
        "macro-set-1",
    ]));
    assert_eq!(macro_set["command"], "program-set-humanoit-macro");
    assert_eq!(macro_set["receipt"]["new_revision"].as_u64(), Some(9));
    assert_eq!(
        macro_set["program"]["humanoit_macro_override_count"].as_u64(),
        Some(1)
    );
    assert_eq!(
        macro_set["program"]["humanoit_macro"]["values"]["frame"].as_f64(),
        Some(40.0)
    );

    let reset_macro = succeed_json(&strings(&[
        "program-reset-humanoit-macro",
        path_str,
        "9",
        "--json",
    ]));
    assert_eq!(reset_macro["command"], "program-reset-humanoit-macro");
    assert_eq!(reset_macro["receipt"]["new_revision"].as_u64(), Some(10));
    assert_eq!(
        reset_macro["program"]["humanoit_macro_override_count"].as_u64(),
        Some(0)
    );
    assert!(reset_macro["program"]["humanoit_macro"].is_object());

    let clear_macro = succeed_json(&strings(&[
        "program-clear-humanoit-macro",
        path_str,
        "10",
        "--json",
    ]));
    assert_eq!(clear_macro["command"], "program-clear-humanoit-macro");
    assert_eq!(clear_macro["receipt"]["new_revision"].as_u64(), Some(11));
    assert!(clear_macro["program"]["humanoit_macro"].is_null());

    let before_failed_macro_publish = fs::read(&path).unwrap();
    let failed_macro_publish = cli(&strings(&[
        "program-publish-humanoit-macro-to-character-document",
        path_str,
        "11",
        "--json",
    ]));
    assert!(!failed_macro_publish.status.success());
    assert!(
        String::from_utf8_lossy(&failed_macro_publish.stderr)
            .contains("no humanoit macro state is attached")
    );
    assert_eq!(fs::read(&path).unwrap(), before_failed_macro_publish);

    // A serialized HumanoitMacroState object is accepted as well.
    let macro_set_serialized = succeed_json(&strings(&[
        "program-set-humanoit-macro",
        path_str,
        "11",
        r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":30.0}}"#,
        "--json",
    ]));
    assert_eq!(
        macro_set_serialized["receipt"]["new_revision"].as_u64(),
        Some(12)
    );

    let published_macro = succeed_json(&strings(&[
        "program-publish-humanoit-macro-to-character-document",
        path_str,
        "12",
        "--json",
    ]));
    assert_eq!(
        published_macro["command"],
        "program-publish-humanoit-macro-to-character-document"
    );
    assert_eq!(
        published_macro["receipt"]["new_revision"].as_u64(),
        Some(13)
    );
    assert_eq!(
        published_macro["receipt"]["changed_components"][0],
        "character"
    );
    assert_eq!(
        published_macro["program"]["character_document"]["humanoit_macro"]["values"]["frame"]
            .as_f64(),
        Some(30.0)
    );
    assert!(published_macro["program"]["body_controls"].is_null());

    // Replay the early single-body request id after later revisions: the
    // complete SetBodyControls command is rebuilt from ledger pre-state and
    // returns the original receipt without a new revision.
    let body_replay = succeed_json(&strings(&[
        "program-set-body-control",
        path_str,
        "4",
        "proportions.height",
        "7.5",
        "--json",
        "--actor",
        "cli-body",
        "--request-id",
        "body-single-1",
    ]));
    assert_eq!(body_replay["receipt"]["new_revision"].as_u64(), Some(5));
    assert_eq!(body_replay["program"]["revision"].as_u64(), Some(13));

    let macro_replay = succeed_json(&strings(&[
        "program-set-humanoit-macro",
        path_str,
        "8",
        r#"{"frame":40.0}"#,
        "--json",
        "--actor",
        "macro-cli",
        "--request-id",
        "macro-set-1",
    ]));
    assert_eq!(macro_replay["receipt"]["new_revision"].as_u64(), Some(9));
    assert_eq!(macro_replay["program"]["revision"].as_u64(), Some(13));

    // Stale new commands fail closed without changing the saved bytes.
    let bytes_before_stale = fs::read(&path).unwrap();
    let stale = cli(&strings(&[
        "program-clear-humanoit-macro",
        path_str,
        "11",
        "--json",
    ]));
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("stale revision"));
    assert_eq!(fs::read(&path).unwrap(), bytes_before_stale);

    // Typed macro validation rejects out-of-range bare-map values.
    let invalid_macro = cli(&strings(&[
        "program-set-humanoit-macro",
        path_str,
        "13",
        r#"{"frame":500.0}"#,
        "--json",
    ]));
    assert!(!invalid_macro.status.success());
    assert!(String::from_utf8_lossy(&invalid_macro.stderr).contains("invalid humanoit macro"));
    assert_eq!(fs::read(&path).unwrap(), bytes_before_stale);

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 13);
    assert_eq!(reopened.history().len(), 13);
    assert!(reopened.body_controls().is_none());
    assert!(reopened.humanoit_macro().is_some());
    assert!(
        reopened
            .character_document()
            .and_then(CharacterDocument::humanoit_macro)
            .is_some()
    );
}

#[test]
fn program_replace_look_cli_accepts_typed_file_and_replays() {
    let look_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/persona-mc-tina-look.json");
    let Ok(_look_json) = fs::read_to_string(&look_path) else {
        eprintln!(
            "skipping CLI ReplaceLook test: {} is absent",
            look_path.display()
        );
        return;
    };
    let look_str = look_path.to_str().unwrap();
    let temp = TempDir::new("look-cli");
    let path = save_new_program(&temp.path, "Look CLI");
    let path_str = path.to_str().unwrap();

    let replaced = succeed_json(&strings(&[
        "program-replace-look",
        path_str,
        "0",
        look_str,
        "--json",
        "--actor",
        "look-cli",
        "--request-id",
        "look-1",
    ]));
    assert_eq!(replaced["command"], "program-replace-look");
    assert_eq!(replaced["receipt"]["new_revision"].as_u64(), Some(1));
    assert_eq!(replaced["receipt"]["changed_components"][0], "look");
    assert_eq!(
        replaced["program"]["look"]["schema"],
        "foreplay.mhpkg-look/1"
    );

    let replay = succeed_json(&strings(&[
        "program-replace-look",
        path_str,
        "0",
        look_str,
        "--json",
        "--actor",
        "look-cli",
        "--request-id",
        "look-1",
    ]));
    assert_eq!(replay["receipt"], replaced["receipt"]);
    assert_eq!(replay["program"]["revision"].as_u64(), Some(1));

    let before_stale = fs::read(&path).unwrap();
    let stale = cli(&strings(&[
        "program-replace-look",
        path_str,
        "0",
        look_str,
        "--json",
    ]));
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("stale revision"));
    assert_eq!(fs::read(&path).unwrap(), before_stale);

    let bad_look = temp.path.join("bad-look.json");
    fs::write(&bad_look, "{}").unwrap();
    let invalid = cli(&strings(&[
        "program-replace-look",
        path_str,
        "1",
        bad_look.to_str().unwrap(),
        "--json",
    ]));
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("invalid look JSON"));
    assert_eq!(fs::read(&path).unwrap(), before_stale);

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 1);
    assert!(reopened.look().is_some());
}

#[test]
fn program_cli_help_lists_all_program_subcommands_and_parses_usage() {
    let temp = TempDir::new("help");
    let path = save_new_program(&temp.path, "Help CLI");
    let path_str = path.to_str().unwrap();

    let help = cli(&strings(&["--help"]));
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout);
    for command in [
        "program-show",
        "program-set-title",
        "program-replace-look",
        "program-set-body-controls",
        "program-set-body-control",
        "program-reset-body-controls",
        "program-clear-body-controls",
        "program-publish-body-controls-to-character-document",
        "program-set-character-controls",
        "program-clear-character-document",
        "program-attach-character",
        "program-set-humanoit-macro",
        "program-reset-humanoit-macro",
        "program-clear-humanoit-macro",
        "program-publish-humanoit-macro-to-character-document",
        "program-set-character-face-pose",
        "program-clear-character-face-pose",
        "program-set-character-rights-ledger",
        "program-clear-character-rights-ledger",
        "program-set-character-authored-groom",
        "program-clear-character-authored-groom",
        "program-set-character-garment",
        "program-clear-character-garment",
        "program-set-character-animation-clip",
        "program-clear-character-animation-clip",
        "program-set-identity-sculpt",
        "program-begin-provider-job-submission",
        "program-undo",
    ] {
        assert!(help.contains(command), "--help missing {command}");
    }

    let missing = cli(&strings(&["program-reset-body-controls", path_str]));
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr)
            .contains("usage: super-persona program-reset-body-controls")
    );

    let bad_revision = cli(&strings(&[
        "program-clear-body-controls",
        path_str,
        "not-a-revision",
    ]));
    assert!(!bad_revision.status.success());
    assert!(
        String::from_utf8_lossy(&bad_revision.stderr)
            .contains("expected revision must be an unsigned integer")
    );

    let bad_macro = cli(&strings(&[
        "program-set-humanoit-macro",
        path_str,
        "0",
        r#"{"notARealMacro":1.0}"#,
    ]));
    assert!(!bad_macro.status.success());
    assert!(String::from_utf8_lossy(&bad_macro.stderr).contains("unknown humanoit macro"));
    assert_eq!(SuperPersonaProgram::open(&path).unwrap().revision(), 0);
}

#[test]
fn program_round24_to_26_character_commands_cli_roundtrip() {
    let temp = TempDir::new("round24-26");
    let character_dir = temp.path.join("character");
    fs::create_dir_all(&character_dir).unwrap();
    let glb_path = character_dir.join("Hero.glb");
    fs::write(
        &glb_path,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"cli-round26"}}"#),
    )
    .unwrap();
    let document_path = character_dir.join("Hero.persona.json");
    let document = CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "CLI round 24-26 character".into(),
        },
    )
    .unwrap();
    write_valid_authored_groom(&document_path);
    let binding_file = character_dir.join("Hair.pgbind");
    let curves_file = character_dir.join("Hair.pgdraw");
    let groom_receipt = document
        .validated_authored_groom(&document_path, &binding_file, &curves_file)
        .expect("validated groom receipt");
    let groom_json = serde_json::to_string(&groom_receipt).expect("serialize groom receipt");

    let mut ledger = super_persona::RightsLedger::new();
    ledger.insert(super_persona::RightsRecord::new(
        "assets/hero.glb",
        "LicenseRef-Foreplay-Original",
        super_persona::RedistributionClass::Redistributable,
    ));
    let ledger_json = serde_json::to_string(&ledger).expect("serialize rights ledger");

    let path = save_new_program(&temp.path, "Round 24-26 CLI");
    let path_str = path.to_str().unwrap();
    let document_str = document_path.to_str().unwrap();

    let attached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "0",
        document_str,
        "--json",
    ]));
    assert_eq!(attached["receipt"]["new_revision"].as_u64(), Some(1));

    let pose = succeed_json(&strings(&[
        "program-set-character-face-pose",
        path_str,
        "1",
        "smile",
        "--json",
        "--actor",
        "pose-cli",
        "--request-id",
        "pose-cli-1",
    ]));
    assert_eq!(pose["command"], "program-set-character-face-pose");
    assert_eq!(pose["receipt"]["new_revision"].as_u64(), Some(2));
    assert_eq!(pose["program"]["character_document"]["face_pose"], "smile");

    let pose_replay = succeed_json(&strings(&[
        "program-set-character-face-pose",
        path_str,
        "1",
        "smile",
        "--json",
        "--actor",
        "pose-cli",
        "--request-id",
        "pose-cli-1",
    ]));
    assert_eq!(pose_replay["receipt"], pose["receipt"]);
    assert_eq!(pose_replay["program"]["revision"].as_u64(), Some(2));

    let cleared_pose = succeed_json(&strings(&[
        "program-clear-character-face-pose",
        path_str,
        "2",
        "--json",
    ]));
    assert_eq!(cleared_pose["receipt"]["new_revision"].as_u64(), Some(3));
    assert!(cleared_pose["program"]["character_document"]["face_pose"].is_null());

    let rights = succeed_json(&strings(&[
        "program-set-character-rights-ledger",
        path_str,
        "3",
        &ledger_json,
        "--json",
        "--request-id",
        "rights-cli-1",
    ]));
    assert_eq!(rights["command"], "program-set-character-rights-ledger");
    assert_eq!(rights["receipt"]["new_revision"].as_u64(), Some(4));
    assert_eq!(
        rights["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]["asset_id"],
        "assets/hero.glb"
    );

    let cleared_rights = succeed_json(&strings(&[
        "program-clear-character-rights-ledger",
        path_str,
        "4",
        "--json",
    ]));
    assert_eq!(cleared_rights["receipt"]["new_revision"].as_u64(), Some(5));
    assert!(cleared_rights["program"]["character_document"]["rights_ledger"].is_null());

    let groom = succeed_json(&strings(&[
        "program-set-character-authored-groom",
        path_str,
        "5",
        &groom_json,
        "--json",
        "--request-id",
        "groom-cli-1",
    ]));
    assert_eq!(groom["command"], "program-set-character-authored-groom");
    assert_eq!(groom["receipt"]["new_revision"].as_u64(), Some(6));
    assert_eq!(
        groom["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
        "Hair.pgbind"
    );
    assert_eq!(
        groom["program"]["character_document"]["authored_groom"]["source_sha256"],
        document.source().sha256.as_str()
    );

    let before_invalid = fs::read(&path).unwrap();
    let mut invalid_groom: Value = serde_json::from_str(&groom_json).unwrap();
    invalid_groom["bogus"] = serde_json::json!(true);
    let invalid_groom = cli(&strings(&[
        "program-set-character-authored-groom",
        path_str,
        "6",
        &serde_json::to_string(&invalid_groom).unwrap(),
        "--json",
    ]));
    assert!(!invalid_groom.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_groom.stderr)
            .contains("invalid CharacterGroomReceipt JSON")
    );
    assert_eq!(fs::read(&path).unwrap(), before_invalid);

    let invalid_ledger = cli(&strings(&[
        "program-set-character-rights-ledger",
        path_str,
        "6",
        r#"{"entries":{},"extra":true}"#,
        "--json",
    ]));
    assert!(!invalid_ledger.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_ledger.stderr)
            .contains("unknown rights ledger field 'extra'")
    );
    assert_eq!(fs::read(&path).unwrap(), before_invalid);

    let invalid_pose = cli(&strings(&[
        "program-set-character-face-pose",
        path_str,
        "6",
        "wink",
        "--json",
    ]));
    assert!(!invalid_pose.status.success());
    assert!(String::from_utf8_lossy(&invalid_pose.stderr).contains("invalid character face pose"));
    assert_eq!(fs::read(&path).unwrap(), before_invalid);

    let cleared_groom = succeed_json(&strings(&[
        "program-clear-character-authored-groom",
        path_str,
        "6",
        "--json",
    ]));
    assert_eq!(cleared_groom["receipt"]["new_revision"].as_u64(), Some(7));
    assert!(cleared_groom["program"]["character_document"]["authored_groom"].is_null());

    let undo = succeed_json(&strings(&["program-undo", path_str, "7", "--json"]));
    assert_eq!(undo["receipt"]["new_revision"].as_u64(), Some(8));
    assert_eq!(
        undo["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
        "Hair.pgbind"
    );

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 8);
    assert_eq!(reopened.history().len(), 8);
    let reopened_document = reopened.character_document().expect("reopened document");
    assert!(reopened_document.face_pose().is_none());
    assert!(reopened_document.rights_ledger().is_none());
    assert_eq!(
        reopened_document
            .authored_groom()
            .expect("reopened authored groom")
            .binding_relative_path(),
        "Hair.pgbind"
    );
}

#[test]
fn program_character_garment_cli_roundtrip() {
    let temp = TempDir::new("garment");
    let character_dir = temp.path.join("character");
    fs::create_dir_all(&character_dir).unwrap();
    let glb_path = character_dir.join("Hero.glb");
    fs::write(
        &glb_path,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"cli-garment"}}"#),
    )
    .unwrap();
    let document_path = character_dir.join("Hero.persona.json");
    let document = CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "CLI garment character".into(),
        },
    )
    .unwrap();
    let garment_dir = character_dir.join("Outfits");
    fs::create_dir_all(&garment_dir).unwrap();
    let garment_path = garment_dir.join("Top.glb");
    fs::write(&garment_path, garment_glb()).unwrap();
    let attachment = document
        .validated_garment_attachment(&document_path, "outfit_top", &garment_path)
        .unwrap();
    let garment_json = serde_json::to_string(&attachment).unwrap();

    let path = save_new_program(&temp.path, "Garment CLI");
    let path_str = path.to_str().unwrap();
    let document_str = document_path.to_str().unwrap();

    let attached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "0",
        document_str,
        "--json",
    ]));
    assert_eq!(attached["receipt"]["new_revision"].as_u64(), Some(1));

    let set = succeed_json(&strings(&[
        "program-set-character-garment",
        path_str,
        "1",
        &garment_json,
        "--json",
        "--request-id",
        "garment-cli-1",
    ]));
    assert_eq!(set["command"], "program-set-character-garment");
    assert_eq!(set["receipt"]["new_revision"].as_u64(), Some(2));
    assert_eq!(
        set["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
        "outfit_top"
    );
    assert_eq!(
        set["program"]["character_document"]["garments"]["outfit_top"]["relative_path"],
        "Outfits/Top.glb"
    );

    let replay = succeed_json(&strings(&[
        "program-set-character-garment",
        path_str,
        "1",
        &garment_json,
        "--json",
        "--request-id",
        "garment-cli-1",
    ]));
    assert_eq!(replay["receipt"], set["receipt"]);
    assert_eq!(replay["program"]["revision"].as_u64(), Some(2));

    let before_invalid = fs::read(&path).unwrap();
    let mut invalid: Value = serde_json::from_str(&garment_json).unwrap();
    invalid["bogus"] = serde_json::json!(true);
    let invalid = cli(&strings(&[
        "program-set-character-garment",
        path_str,
        "2",
        &serde_json::to_string(&invalid).unwrap(),
        "--json",
    ]));
    assert!(!invalid.status.success());
    assert!(
        String::from_utf8_lossy(&invalid.stderr)
            .contains("invalid CharacterGarmentAttachment JSON")
    );
    assert_eq!(fs::read(&path).unwrap(), before_invalid);

    let cleared = succeed_json(&strings(&[
        "program-clear-character-garment",
        path_str,
        "2",
        "outfit_top",
        "--json",
    ]));
    assert_eq!(cleared["command"], "program-clear-character-garment");
    assert_eq!(cleared["receipt"]["new_revision"].as_u64(), Some(3));
    assert!(cleared["program"]["character_document"]["garments"].is_null());

    let before_missing = fs::read(&path).unwrap();
    let missing = cli(&strings(&[
        "program-clear-character-garment",
        path_str,
        "3",
        "outfit_top",
        "--json",
    ]));
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("is not attached"));
    assert_eq!(fs::read(&path).unwrap(), before_missing);

    let undo = succeed_json(&strings(&["program-undo", path_str, "3", "--json"]));
    assert_eq!(undo["receipt"]["new_revision"].as_u64(), Some(4));
    assert_eq!(
        undo["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
        "outfit_top"
    );

    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.revision(), 4);
    assert_eq!(reopened.history().len(), 4);
    let reopened_document = reopened.character_document().expect("reopened document");
    assert_eq!(reopened_document.garment_attachments().len(), 1);
    assert_eq!(
        reopened_document
            .garment_attachment("outfit_top")
            .expect("reopened garment")
            .relative_path,
        "Outfits/Top.glb"
    );
}

#[test]
fn program_round31_32_animation_sculpt_and_provider_job_cli_roundtrip() {
    let temp = TempDir::new("round31-32");
    let character_dir = temp.path.join("animated");
    fs::create_dir_all(character_dir.join("Assets")).unwrap();
    let animation_source = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Root"}],
        "accessors": [
            {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
            {"componentType": 5126, "count": 2, "type": "VEC3"}
        ],
        "animations": [{
            "name": "Walk",
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
        }]
    });
    let glb_path = character_dir.join("Assets/Animated GLB.glb");
    fs::write(
        &glb_path,
        glb(&serde_json::to_vec(&animation_source).unwrap()),
    )
    .unwrap();
    let document_path = character_dir.join("Animated.persona.json");
    let document = CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "CLI animation character".into(),
        },
    )
    .unwrap();
    let clip = document
        .validated_animation_clip(&document_path, "Walk")
        .unwrap();
    let clip_json = serde_json::to_string(&clip).unwrap();

    let rest = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let triangles = vec![[0_u32, 1, 2]];
    let sculpt = SuperPersonaIdentitySculpt {
        rest: rest.clone(),
        triangles: triangles.clone(),
        sculpt_positions: rest.clone(),
        sculpt_triangles: triangles.clone(),
    };
    let sculpt_json = serde_json::to_string(&sculpt).unwrap();
    let mut bad_sculpt = sculpt.clone();
    bad_sculpt.sculpt_triangles = vec![[2_u32, 1, 0]];
    let bad_sculpt_json = serde_json::to_string(&bad_sculpt).unwrap();

    let exact_request = b"cli provider exact request bytes".to_vec();
    let request = ProviderRequest {
        provider: Provider::Meshy,
        operation: Operation::Generate,
        project: "cli-provider-job".to_string(),
        payload_digest: super_persona::ControlTake::sha256(&exact_request),
        estimate: CostEstimate {
            units: 1,
            unit_name: "credits".to_string(),
        },
    };
    let mut ledger = ProviderJobLedger::default();
    ledger.draft("job-1", request).unwrap();
    let exact_request_json = serde_json::to_string(&exact_request).unwrap();
    let unapproved_ledger_json = serde_json::to_string(&ledger).unwrap();
    let review = ledger.get("job-1").unwrap().review_digest();
    ledger.approve("job-1", &review).unwrap();
    let approved_ledger_json = serde_json::to_string(&ledger).unwrap();

    let path = save_new_program(&temp.path, "Round31-32 CLI");
    let path_str = path.to_str().unwrap();
    let document_str = document_path.to_str().unwrap();

    let attached = succeed_json(&strings(&[
        "program-attach-character",
        path_str,
        "0",
        document_str,
        "--json",
    ]));
    assert_eq!(attached["receipt"]["new_revision"].as_u64(), Some(1));

    let clip_set = succeed_json(&strings(&[
        "program-set-character-animation-clip",
        path_str,
        "1",
        &clip_json,
        "--json",
        "--request-id",
        "clip-cli-1",
    ]));
    assert_eq!(clip_set["command"], "program-set-character-animation-clip");
    assert_eq!(clip_set["receipt"]["new_revision"].as_u64(), Some(2));
    assert_eq!(
        clip_set["program"]["character_document"]["animations"]["Walk"]["clip_name"],
        "Walk"
    );

    let clip_replay = succeed_json(&strings(&[
        "program-set-character-animation-clip",
        path_str,
        "1",
        &clip_json,
        "--json",
        "--request-id",
        "clip-cli-1",
    ]));
    assert_eq!(clip_replay["receipt"], clip_set["receipt"]);
    assert_eq!(clip_replay["program"]["revision"].as_u64(), Some(2));

    let before_invalid_clip = fs::read(&path).unwrap();
    let mut invalid_clip: Value = serde_json::from_str(&clip_json).unwrap();
    invalid_clip["channels"] = serde_json::json!(0);
    let invalid_clip = cli(&strings(&[
        "program-set-character-animation-clip",
        path_str,
        "2",
        &serde_json::to_string(&invalid_clip).unwrap(),
        "--json",
    ]));
    assert!(!invalid_clip.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_clip.stderr).contains("invalid CharacterAnimationClip")
    );
    assert_eq!(fs::read(&path).unwrap(), before_invalid_clip);

    let clip_cleared = succeed_json(&strings(&[
        "program-clear-character-animation-clip",
        path_str,
        "2",
        "Walk",
        "--json",
    ]));
    assert_eq!(
        clip_cleared["command"],
        "program-clear-character-animation-clip"
    );
    assert_eq!(clip_cleared["receipt"]["new_revision"].as_u64(), Some(3));
    assert!(clip_cleared["program"]["character_document"]["animations"].is_null());

    let before_missing_clip = fs::read(&path).unwrap();
    let missing_clip = cli(&strings(&[
        "program-clear-character-animation-clip",
        path_str,
        "3",
        "Walk",
        "--json",
    ]));
    assert!(!missing_clip.status.success());
    assert!(String::from_utf8_lossy(&missing_clip.stderr).contains("is not attached"));
    assert_eq!(fs::read(&path).unwrap(), before_missing_clip);

    let clip_undo = succeed_json(&strings(&["program-undo", path_str, "3", "--json"]));
    assert_eq!(clip_undo["receipt"]["new_revision"].as_u64(), Some(4));
    assert_eq!(
        clip_undo["program"]["character_document"]["animations"]["Walk"]["clip_name"],
        "Walk"
    );

    let before_bad_sculpt = fs::read(&path).unwrap();
    let bad_sculpt = cli(&strings(&[
        "program-set-identity-sculpt",
        path_str,
        "4",
        &bad_sculpt_json,
        "--json",
    ]));
    assert!(!bad_sculpt.status.success());
    assert!(
        String::from_utf8_lossy(&bad_sculpt.stderr)
            .to_lowercase()
            .contains("topology")
    );
    assert_eq!(fs::read(&path).unwrap(), before_bad_sculpt);

    let mut unknown_sculpt: Value = serde_json::from_str(&sculpt_json).unwrap();
    unknown_sculpt["bogus"] = serde_json::json!(true);
    let unknown_sculpt = cli(&strings(&[
        "program-set-identity-sculpt",
        path_str,
        "4",
        &serde_json::to_string(&unknown_sculpt).unwrap(),
        "--json",
    ]));
    assert!(!unknown_sculpt.status.success());
    assert!(
        String::from_utf8_lossy(&unknown_sculpt.stderr)
            .contains("unknown identity sculpt field 'bogus'")
    );
    assert_eq!(fs::read(&path).unwrap(), before_bad_sculpt);

    let sculpt_set = succeed_json(&strings(&[
        "program-set-identity-sculpt",
        path_str,
        "4",
        &sculpt_json,
        "--json",
        "--request-id",
        "sculpt-cli-1",
    ]));
    assert_eq!(sculpt_set["command"], "program-set-identity-sculpt");
    assert_eq!(sculpt_set["receipt"]["new_revision"].as_u64(), Some(5));
    assert_eq!(
        sculpt_set["receipt"]["changed_components"],
        serde_json::json!(["identity_sculpt"])
    );
    let sculpt_replay = succeed_json(&strings(&[
        "program-set-identity-sculpt",
        path_str,
        "4",
        &sculpt_json,
        "--json",
        "--request-id",
        "sculpt-cli-1",
    ]));
    assert_eq!(sculpt_replay["receipt"], sculpt_set["receipt"]);
    assert_eq!(sculpt_replay["program"]["revision"].as_u64(), Some(5));

    let before_provider = fs::read(&path).unwrap();
    let not_approved = cli(&strings(&[
        "program-begin-provider-job-submission",
        path_str,
        "5",
        &unapproved_ledger_json,
        "job-1",
        &exact_request_json,
        "--json",
    ]));
    assert!(!not_approved.status.success());
    assert!(
        String::from_utf8_lossy(&not_approved.stderr)
            .to_lowercase()
            .contains("not approved")
    );
    assert_eq!(fs::read(&path).unwrap(), before_provider);

    let invalid_exact_request = cli(&strings(&[
        "program-begin-provider-job-submission",
        path_str,
        "5",
        &approved_ledger_json,
        "job-1",
        "[256]",
        "--json",
    ]));
    assert!(!invalid_exact_request.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_exact_request.stderr)
            .contains("exact_request items must be integers 0..=255")
    );
    assert_eq!(fs::read(&path).unwrap(), before_provider);

    let submitted = succeed_json(&strings(&[
        "program-begin-provider-job-submission",
        path_str,
        "5",
        &approved_ledger_json,
        "job-1",
        &exact_request_json,
        "--json",
        "--request-id",
        "job-cli-1",
    ]));
    assert_eq!(
        submitted["command"],
        "program-begin-provider-job-submission"
    );
    assert_eq!(submitted["receipt"]["new_revision"].as_u64(), Some(6));
    assert_eq!(
        submitted["receipt"]["changed_components"],
        serde_json::json!(["provider_job_ledger"])
    );

    let job_replay = succeed_json(&strings(&[
        "program-begin-provider-job-submission",
        path_str,
        "5",
        &approved_ledger_json,
        "job-1",
        &exact_request_json,
        "--json",
        "--request-id",
        "job-cli-1",
    ]));
    assert_eq!(job_replay["receipt"], submitted["receipt"]);
    assert_eq!(job_replay["program"]["revision"].as_u64(), Some(6));

    let reloaded = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reloaded.revision(), 6);
    assert_eq!(reloaded.snapshot().identity_sculpt.as_ref(), Some(&sculpt));
    assert!(matches!(
        reloaded
            .snapshot()
            .provider_job_ledger
            .as_ref()
            .unwrap()
            .get("job-1")
            .unwrap()
            .state(),
        ProviderJobState::Submitting
    ));

    let undo = succeed_json(&strings(&["program-undo", path_str, "6", "--json"]));
    assert_eq!(undo["receipt"]["new_revision"].as_u64(), Some(7));
    let reloaded = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reloaded.revision(), 7);
    assert!(reloaded.snapshot().provider_job_ledger.is_none());
    assert_eq!(reloaded.snapshot().identity_sculpt.as_ref(), Some(&sculpt));
    let document = reloaded.character_document().expect("document after undo");
    assert_eq!(document.animation_clips().len(), 1);
    assert!(document.animation_clip("Walk").is_some());
}
