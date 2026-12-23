# G7-3 — Studio-visible undo after an agent/MCP edit (round 53)

**Status:** the G7-3 clause "a successful agent edit is one undoable command
visible in Studio" now has a checked-in end-to-end proof. **G7-3 is not closed
by this slice alone:** round 51/52 still record the missing SuperPersona OSC
bridge, and the gate needs a re-audit. G7 remains round-51 **FAIL 2 PASS / 2
FAIL**; this is component evidence, not a gate receipt.

## Current behavior before this round

- The open Studio `SuperPersonaSession` holds an in-memory `SuperPersonaProgram`
  bound to the revision it opened (or last saved). After an MCP/CLI writer
  commits a newer file revision, Studio's `apply`/`save` returns
  `stale revision: expected N, actual N+1` and the state is unchanged; the
  Studio `last_status` shows the error.
- A Studio "Open project" of the same path already re-opens the file and
  rebuilds the session undo/redo stacks from the append-only ledger. There was
  no dedicated reload method/button and no test that an external edit then
  becomes Studio-undoable.

## What was added (minimal)

- `PersonaStudioPanel::reload_super_persona_project()` — takes the already-open
  project path, calls `open_super_persona_project(path)` (i.e.
  `SuperPersonaSession::open`), replacing the stale program and rebuilding the
  whole-state undo/redo stacks from the file's revision ledger. On success it
  sets `last_status = "Reloaded Super Persona project from disk (revision A ->
  B); undo history rebuilt from the revision ledger"`; a failure keeps the
  previous project.
- A **Reload from disk** button next to **Open project** in the Studio Super
  Persona project section (enabled when a project is open) with a hover text
  explaining the stale-session recovery.
- No new MCP/harness command, no OSC, no new program revision type. The
  existing `undo_super_persona()` (ledger snapshot restore) and auto-save are
  what makes the reloaded agent revision undoable.

## Checked-in end-to-end test

`crates/foreplay-editor/tests/g7_3_studio_undo_agent_edit.rs` —
`studio_reloads_and_undoes_an_mcp_edit_made_through_the_same_selection`:

1. Studio opens a project and attaches a CharacterDocument → rev 1.
2. `SuperPersonaMcp::with_allowed_roots(dir)` calls
   `super_persona_select_character` with `path`, `expected_revision: 1` and
   the `character_document_path` → persisted selection snapshot rev 1.
3. `super_persona_set_title` **without `path`** (default target = persisted
   selection), `expected_revision: 1`, actor `g7-3-mcp-agent`, request id
   `g7-3-mcp-title-1`, title `"Agent edit via MCP selection"` → rev 2.
4. A second MCP edit with `expected_revision: 1` returns
   `stale revision: expected 1, actual 2`; the file stays at rev 2.
5. Studio still has rev 1 in memory: `set_super_persona_title(...)` fails with
   the stale revision error, `last_status` contains it, and Studio's revision
   and title remain unchanged (no overwrite of the agent edit).
6. `panel.reload_super_persona_project()` → rev 2, title
   `"Agent edit via MCP selection"`, title input synced, `can_undo()` true.
   The reloaded ledger's last record is rev 2, actor `g7-3-mcp-agent`,
   `SuperPersonaChange::Command(SuperPersonaCommand::SetTitle { ... })`.
7. `panel.undo_super_persona()` → `(2, 3)`, changed components `["title"]`,
   title back to `"G7-3 Studio undo project"`, last status shows
   `Super Persona revision 3 committed`; ledger record is
   `SuperPersonaChange::Undo { undone_revision: 2 }`; a fresh
   `SuperPersonaProgram::open` reads rev 3 with the restored title (auto-save).
8. `super_persona_get_selection` still reports `selected: true` for the same
   project path (selection snapshot revision stays 1 as designed);
   `super_persona_show` sees rev 3 / restored title; reselecting with
   `expected_revision: 3` succeeds.

## Verification (round 53)

```text
cargo test -p foreplay-editor --test g7_3_studio_undo_agent_edit
    1 passed; 0 failed
cargo test -p foreplay-editor --test g7_scene_reload_integrity
    1 passed; 0 failed
cargo test -p foreplay-editor --lib super_persona_session
    19 passed; 0 failed   (236 filtered out)
cargo test -p foreplay-editor --lib persona_studio
    42 passed; 0 failed; 3 ignored   (210 filtered out)
cargo test -p foreplay-harness --lib super_persona
    24 passed; 0 failed   (86 filtered out)
```

## Exact closure / limits

- **Closes:** the G7-3 gap "no dedicated proof that an agent edit is
  visible+undoable in Studio under the selection". The test uses the same
  persisted selection to commit the agent edit, then proves the Studio reload +
  undo makes it visible and undoable.
- **Does not close G7-3:** the SuperPersona OSC bridge is still missing (round
  51/52 status), selection remains a snapshot (snapshot revision stays 1 after
  the edit; re-select at rev 3 is required), and no gate re-audit occurred.
- Reload is explicit (button/method), not automatic on a stale error.
- No new publish-release semantics; `super_persona_export_revision_package`
  from round 52 is unchanged.
