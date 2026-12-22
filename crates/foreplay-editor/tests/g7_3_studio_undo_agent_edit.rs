// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G7-3 round 53: Studio-visible undo after an agent/MCP edit made through the
//! persisted character selection.
//!
//! The MCP selects a character revision, then edits its title with `path`
//! omitted (the selection is the default target). Then the already-open Studio
//! session observes a stale revision, reloads the project from disk so the
//! ledger-seeded undo stack includes the agent command, and undoes it through
//! the Studio Super Persona undo path — committing a new revision and
//! auto-saving.

use std::fs;
use std::path::PathBuf;

use foreplay_editor::persona_studio::PersonaStudioPanel;
use foreplay_harness::super_persona_mcp::{SuperPersonaMcp, dispatch};
use serde_json::json;
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, SuperPersonaChange,
    SuperPersonaCommand, SuperPersonaProgram,
};

fn temp_dir() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "foreplay-g7-3-studio-undo-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Tiny glTF 2.0 binary accepted by `CharacterDocument::create` (asset only).
fn simple_glb() -> Vec<u8> {
    let json = br#"{"asset":{"version":"2.0"}}"#;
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

#[test]
fn studio_reloads_and_undoes_an_mcp_edit_made_through_the_same_selection() {
    let dir = temp_dir();
    let glb_path = dir.join("Hero.glb");
    fs::write(&glb_path, simple_glb()).unwrap();
    let document_path = dir.join("Hero.persona.json");
    CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Local,
            label: "G7-3 Studio undo hero".into(),
        },
    )
    .unwrap();
    let project_file = SuperPersonaProgram::new_project("G7-3 Studio undo project")
        .unwrap()
        .save(&dir)
        .unwrap();
    let project_text = fs::canonicalize(&project_file).unwrap().display().to_string();
    let document_text = document_path.display().to_string();

    // Studio opens the project and attaches its CharacterDocument → rev 1.
    let mut panel = PersonaStudioPanel::new("G7-3 Studio undo");
    panel.open_super_persona_project(&project_file).unwrap();
    panel
        .attach_super_persona_character_document(&document_path)
        .unwrap();
    assert_eq!(panel.super_persona.revision(), Some(1));
    assert_eq!(panel.super_persona.title(), Some("G7-3 Studio undo project"));

    // The agent selects that exact character/revision through MCP.
    let state = SuperPersonaMcp::with_allowed_roots(vec![dir.clone()]);
    let selected = dispatch(
        &state,
        "super_persona_select_character",
        &json!({
            "path": project_text,
            "expected_revision": 1,
            "character_document_path": document_text,
        }),
    )
    .expect("MCP selects the Studio project revision");
    assert_eq!(selected["selection"]["project_revision"], 1);
    assert_eq!(selected["selection"]["title"], "G7-3 Studio undo project");

    // Agent edit uses the persisted selection (path omitted) → rev 2.
    let edited = dispatch(
        &state,
        "super_persona_set_title",
        &json!({
            "expected_revision": 1,
            "title": "Agent edit via MCP selection",
            "actor": "g7-3-mcp-agent",
            "request_id": "g7-3-mcp-title-1",
        }),
    )
    .expect("MCP edits the selected character");
    assert_eq!(edited["receipt"]["new_revision"], 2);
    assert_eq!(edited["program"]["title"], "Agent edit via MCP selection");

    // A second agent edit based on the old revision is a conflict.
    let conflict = dispatch(
        &state,
        "super_persona_set_title",
        &json!({"expected_revision": 1, "title": "Stale MCP edit"}),
    )
    .expect_err("stale MCP edit must conflict");
    assert!(
        conflict.contains("stale revision: expected 1, actual 2"),
        "{conflict}"
    );
    assert_eq!(
        SuperPersonaProgram::open(&project_file).unwrap().title(),
        "Agent edit via MCP selection"
    );

    // The still-open Studio session is stale and sees the stale error.
    let error = panel
        .set_super_persona_title("Studio stale write")
        .expect_err("Studio's stale in-memory program must not overwrite the agent edit");
    assert!(error.contains("stale revision"), "{error}");
    assert!(
        panel
            .last_status
            .as_deref()
            .unwrap_or_default()
            .contains("stale revision"),
        "Studio shows the stale error: {:?}",
        panel.last_status
    );
    assert_eq!(panel.super_persona.revision(), Some(1));
    assert_eq!(panel.super_persona.title(), Some("G7-3 Studio undo project"));

    // Reload from disk: the external revision becomes visible and the whole
    // undo history is rebuilt from the ledger (the agent command is in it).
    panel.reload_super_persona_project().unwrap();
    assert_eq!(panel.super_persona.revision(), Some(2));
    assert_eq!(panel.super_persona.title(), Some("Agent edit via MCP selection"));
    assert_eq!(panel.super_persona_title_input, "Agent edit via MCP selection");
    assert!(
        panel
            .last_status
            .as_deref()
            .unwrap_or_default()
            .starts_with("Reloaded Super Persona project from disk"),
        "{:?}",
        panel.last_status
    );
    assert!(panel.super_persona.can_undo());

    let agent_record = panel
        .super_persona
        .program()
        .unwrap()
        .history()
        .last()
        .expect("reloaded ledger has the agent revision")
        .clone();
    assert_eq!(agent_record.revision, 2);
    assert_eq!(agent_record.actor, "g7-3-mcp-agent");
    assert_eq!(
        agent_record.change,
        SuperPersonaChange::Command(SuperPersonaCommand::SetTitle {
            title: "Agent edit via MCP selection".to_string(),
        })
    );

    // Studio-visible undo: undo_super_persona commits rev 3 and auto-saves.
    let undo = panel.undo_super_persona().unwrap();
    assert_eq!((undo.previous_revision, undo.new_revision), (2, 3));
    assert_eq!(undo.changed_components, vec!["title".to_string()]);
    assert_eq!(panel.super_persona.revision(), Some(3));
    assert_eq!(panel.super_persona.title(), Some("G7-3 Studio undo project"));
    assert!(
        panel
            .last_status
            .as_deref()
            .unwrap_or_default()
            .contains("Super Persona revision 3 committed"),
        "{:?}",
        panel.last_status
    );
    assert_eq!(
        panel
            .super_persona
            .program()
            .unwrap()
            .history()
            .last()
            .unwrap()
            .change,
        SuperPersonaChange::Undo { undone_revision: 2 }
    );
    assert_eq!(
        SuperPersonaProgram::open(&project_file).unwrap().revision(),
        3,
        "Studio's undo is auto-saved"
    );
    assert_eq!(
        SuperPersonaProgram::open(&project_file).unwrap().title(),
        "G7-3 Studio undo project"
    );

    // The selection still identifies the same project after the Studio undo.
    let selection = dispatch(&state, "super_persona_get_selection", &json!({}))
        .expect("read selection");
    assert_eq!(selection["selected"], true);
    assert_eq!(selection["selection"]["project_path"], project_text);
    assert_eq!(selection["selection"]["project_revision"], 1);

    // The MCP sees the new revision/title now; reselecting at rev 3 works.
    let shown = dispatch(&state, "super_persona_show", &json!({})).expect("show after undo");
    assert_eq!(shown["program"]["revision"], 3);
    assert_eq!(shown["program"]["title"], "G7-3 Studio undo project");
    let reselected = dispatch(
        &state,
        "super_persona_select_character",
        &json!({"expected_revision": 3}),
    )
    .expect("reselect the same character at Studio's new revision");
    assert_eq!(reselected["selection"]["project_revision"], 3);

    let _ = fs::remove_dir_all(&dir);
}
