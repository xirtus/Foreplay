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
