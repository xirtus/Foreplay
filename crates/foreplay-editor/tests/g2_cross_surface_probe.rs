// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round-21/22 G2 cross-surface probe: CLI write -> harness/MCP show -> an
//! already-open Studio session. It asserts the revived stale guard rejects the
//! old Studio session before it can mutate or overwrite the fresh file.

use std::path::PathBuf;

use foreplay_editor::super_persona_session::SuperPersonaSession;
use foreplay_harness::super_persona_mcp::{SuperPersonaMcp, dispatch};
use serde_json::json;
use super_persona::{SuperPersonaCommand, SuperPersonaProgram};

fn temp_dir() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "foreplay-g2-cross-surface-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn title(text: &str) -> SuperPersonaCommand {
    SuperPersonaCommand::SetTitle {
        title: text.to_string(),
    }
}

#[test]
fn cli_harness_mcp_and_open_studio_session_rejects_stale_studio_writer() {
    let dir = temp_dir();
    let path = SuperPersonaProgram::new_project("G2 cross surface")
        .unwrap()
        .save(&dir)
        .unwrap();
    let path_text = path.display().to_string();

    // Studio opens first at revision 0 and keeps its own in-memory Program.
    let mut studio = SuperPersonaSession::open(&path).unwrap();
    assert_eq!(studio.revision(), Some(0));

    // The CLI writes the same project through the shared program API.
    let args = vec![
        "program-set-title".to_string(),
        path_text.clone(),
        "0".to_string(),
        "CLI writer".to_string(),
        "--json".to_string(),
    ];
    let cli_text = super_persona::program_cli::run_program_cli_args(&args).unwrap();
    let cli_json: serde_json::Value = serde_json::from_str(&cli_text).unwrap();
    assert_eq!(cli_json["receipt"]["new_revision"], 1);

    // Harness / MCP reopens the file for each call and sees revision 1.
    let mcp = SuperPersonaMcp::with_allowed_roots(vec![dir.clone()]);
    let shown = dispatch(&mcp, "super_persona_show", &json!({"path": path_text})).unwrap();
    assert_eq!(shown["program"]["revision"], 1);
    assert_eq!(shown["program"]["title"], "CLI writer");
    let bytes_after_cli = std::fs::read(&path).unwrap();

    // The already-open Studio session is still at an in-memory revision 0,
    // but both its apply and save now read the file and fail clearly on stale.
    assert_eq!(
        studio.revision(),
        Some(0),
        "Studio session does not observe the CLI/harness revision until it checks"
    );
    let stale_apply = studio
        .apply_at(0, title("Studio stale writer"), None)
        .unwrap_err();
    assert!(
        stale_apply.contains("stale revision: expected 0, actual 1"),
        "unexpected Studio apply error: {stale_apply}"
    );
    assert_eq!(studio.revision(), Some(0));
    assert_eq!(
        studio.program().unwrap().title(),
        "G2 cross surface",
        "stale Studio apply must not mutate the in-memory project"
    );

    let stale_save = studio.save().unwrap_err();
    assert!(
        stale_save.contains("stale revision: expected 0, actual 1"),
        "unexpected Studio save error: {stale_save}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes_after_cli);
    assert_eq!(
        studio.program().unwrap().title(),
        "G2 cross surface",
        "failed Studio save must not clear the stale local state"
    );

    let after_studio = dispatch(&mcp, "super_persona_show", &json!({"path": path_text})).unwrap();
    assert_eq!(after_studio["program"]["revision"], 1);
    assert_eq!(after_studio["program"]["title"], "CLI writer");
    let reopened = SuperPersonaProgram::open(&path).unwrap();
    assert_eq!(reopened.history().len(), 1);
    assert_eq!(reopened.title(), "CLI writer");

    // A fresh Studio open reads the current on-disk revision again.
    let fresh_studio = SuperPersonaSession::open(&path).unwrap();
    assert_eq!(fresh_studio.revision(), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_selected_default_edit_is_visible_and_undoable_in_studio_session() {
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

    let dir = temp_dir();
    let project_dir = dir.join("project");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project_path = SuperPersonaProgram::new_project("Studio selection undo")
        .unwrap()
        .save(&project_dir)
        .unwrap();
    let source = dir.join("Assets/Hero GLB.glb");
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    std::fs::write(
        &source,
        glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
    )
    .unwrap();
    let document_path = dir.join("Hero.persona.json");
    super_persona::CharacterDocument::create(
        &document_path,
        &source,
        super_persona::CharacterSourceProvenance {
            origin: super_persona::CharacterSourceOrigin::Humanoit,
            label: "MCP default-target Studio undo fixture".into(),
        },
    )
    .unwrap();
    let path_text = project_path.display().to_string();
    let mut mcp = SuperPersonaMcp::with_allowed_roots(vec![dir.clone()]);
    mcp.set_selection_state_file(dir.join("selection.json"))
        .unwrap();
    let attached = dispatch(
        &mcp,
        "super_persona_attach_character_document",
        &json!({
            "path": path_text,
            "expected_revision": 0,
            "character_document_path": document_path.display().to_string()
        }),
    )
    .unwrap();
    assert_eq!(attached["receipt"]["new_revision"], 1);
    let selected = dispatch(
        &mcp,
        "super_persona_select_character",
        &json!({"path": path_text, "expected_revision": 1}),
    )
    .unwrap();
    assert_eq!(selected["selection"]["project_revision"], 1);
    assert!(selected["selection"]["character_document_path"].is_string());

    // MCP edit uses the selected default target (no explicit path).
    let edited = dispatch(
        &mcp,
        "super_persona_set_title",
        &json!({"expected_revision": 1, "title": "MCP selected default edit"}),
    )
    .unwrap();
    assert_eq!(edited["receipt"]["new_revision"], 2);
    assert_eq!(edited["program"]["title"], "MCP selected default edit");

    // Studio opens the same saved facade/ledger, not a parallel state.
    let mut studio = SuperPersonaSession::open(&project_path).unwrap();
    assert_eq!(studio.revision(), Some(2));
    assert_eq!(studio.title(), Some("MCP selected default edit"));
    assert!(studio.can_undo());
    let undo = studio.undo().unwrap();
    assert_eq!(undo.new_revision, 3);
    assert_eq!(undo.actor, "undo");
    assert_eq!(undo.changed_components, vec!["title".to_string()]);
    assert_eq!(studio.revision(), Some(3));
    assert_eq!(studio.title(), Some("Studio selection undo"));
    let after_undo = SuperPersonaProgram::open(&project_path).unwrap();
    assert_eq!(after_undo.revision(), 3);
    assert_eq!(after_undo.title(), "Studio selection undo");
    assert_eq!(after_undo.history().len(), 3);
    assert!(matches!(
        after_undo.history().last().unwrap().change,
        super_persona::SuperPersonaChange::Undo { undone_revision: 2 }
    ));

    // The MCP default target sees the Studio undo revision immediately.
    let mcp_after_undo = dispatch(&mcp, "super_persona_show", &json!({})).unwrap();
    assert_eq!(mcp_after_undo["program"]["revision"], 3);
    assert_eq!(mcp_after_undo["program"]["title"], "Studio selection undo");
    let stale = dispatch(
        &mcp,
        "super_persona_set_title",
        &json!({"expected_revision": 1, "title": "stale selected write"}),
    )
    .unwrap_err();
    assert!(stale.contains("stale revision: expected 1, actual 3"), "{stale}");

    // Studio redo restores the MCP edit on the same append-only ledger.
    let redo = studio.redo().unwrap();
    assert_eq!(redo.new_revision, 4);
    assert_eq!(studio.title(), Some("MCP selected default edit"));
    let after_redo = SuperPersonaProgram::open(&project_path).unwrap();
    assert_eq!(after_redo.revision(), 4);
    assert_eq!(after_redo.title(), "MCP selected default edit");
    assert_eq!(after_redo.history().len(), 4);

    let mcp_after_redo = dispatch(&mcp, "super_persona_show", &json!({})).unwrap();
    assert_eq!(mcp_after_redo["program"]["revision"], 4);
    assert_eq!(mcp_after_redo["program"]["title"], "MCP selected default edit");
    let reselected = dispatch(
        &mcp,
        "super_persona_select_character",
        &json!({"expected_revision": 4}),
    )
    .unwrap();
    assert_eq!(reselected["selection"]["project_revision"], 4);

    let _ = std::fs::remove_dir_all(&dir);
}
