# G2 — Edit / revision — round 21 receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision) (lines 662–674).
- **Attempted:** 2026-12-21T09:33:52Z; recorded 09:44:00Z.
- **Result:** **FAIL** — all four bullets fail (existing tests pass; structural gaps remain). No candidate pass receipt.
- **Machine-readable:** [G2-edit-receipt.json](G2-edit-receipt.json). Logs: [logs/](logs/).
- **Named snapshot:** `1b254676ba02b5e6aa9447f30a0756a5f427ae5a20a04e04e99f12ac62bd16e1` at
  09:41:49Z (3,973 files / 20 missing / 670,879,583 B), HEAD `91bbef3e`,
  branch `gemini-wip-2026-12-17`, Cargo.lock `fa120d91…dc88`; worktree not frozen.

## G2-1 — FAIL (same revision / StaleRevision)

**Passes:** on one shared in-memory `SuperPersonaProgram`, `stale_revision_is_a_no_op`
(first writer `user` at rev 0 succeeds → receipt new_revision 1; second writer `agent`
at rev 0 gets `StaleRevision {expected:0, actual:1}`; snapshot unchanged, history len 1).
Current commands return `CommitReceipt` across CLI full-family test (rev 13), Studio
`SuperPersonaSession` and harness tools.

**Fails:**
- Cross-surface probe: Studio opens rev 0 → **CLI** `program-set-title` at rev 0 succeeds
  → **harness/MCP** `super_persona_show` sees rev 1 → the already-open **Studio** session
  still reads rev 0 (no reload/freshness check); its `apply_at(0, SetTitle)` also
  succeeds, and `save()` overwrites the CLI's rev-1 history with a different rev-1
  history (file title `Studio stale writer`, history len 1).
  Log: [cross-surface probe](logs/G2-r21-cross-surface-probe-20261221T0942Z.log),
  test `cli_harness_mcp_and_open_studio_session_can_hold_different_revisions`.
- Two independent `SuperPersonaProgram::open()` at rev 0 both commit at expected 0,
  both return new_revision 1; both saves leave one rev-1 file with the last writer's
  title (`CLI writer`) and history len 1. No `StaleRevision`, no no-mutation guarantee.
  Test `two_open_programs_at_the_same_revision_can_both_commit_and_last_save_wins`.
- No file CAS/lock; harness doc itself states save is a plain file write.

**Smallest fix path:** make save compare-and-swap against the on-disk revision (or hold a
file lock) and return `StaleRevision`; refresh Studio's session before apply. Then test
two same-base writers across CLI/Studio/harness-MCP: one success, one StaleRevision,
loser leaves both memory and file unchanged.

## G2-2 — FAIL (command families / undo digest / redo)

`SuperPersonaCommand` has **13 variants**: `SetTitle`, `ReplaceLook`,
`AttachCharacterDocument`, `SetCharacterControls`, `ClearCharacterDocument`,
`SetBodyControls`, `ResetBodyControls`, `ClearBodyControls`,
`PublishBodyControlsToCharacterDocument`, `SetHumanoitMacro`, `ResetHumanoitMacro`,
`ClearHumanoitMacro`, `PublishHumanoitMacroToCharacterDocument`.

| §4.3 family | Coverage |
| --- | --- |
| source/import | partial: `AttachCharacterDocument` only; no add source / resolve-override import plan / remove source |
| anatomy/identity | partial: body controls + Humanoit macro only; no measurements+locks, regional sculpt, asymmetry, head/body blend, body preset/weights |
| rig/pose | **none** |
| look | partial: whole-spec `ReplaceLook` only; no per-field skin layer, accents, freckles, makeup, eye/teeth, nail, wetness, texture override/variant |
| groom | **none** |
| garments | **none** |
| animation | **none** |
| provenance/export | **none** (publishing copies into CharacterDocument; no rights/notice, export policy or publish revision) |

- **Existing 13 commands round-trip:** pass. CLI full-family test ends at rev 13 and
  `SuperPersonaProgram::open` reads revision 13 + history len 13 + expected state.
- **Undo restores prior canonical digest:** **FAIL.** Probe
  `undo_restores_title_but_not_the_prior_full_canonical_digest`: after `SetTitle` then
  undo, title is restored but `snapshot().canonical_digest()` differs from the prior
  digest because `revision`, `parent_revision` and the append-only `edit_log` advanced.
  There is no digest of editable content excluding ledger metadata. Design tension:
  line 546 says a document hash covers the canonical serialization including the revision
  header, which conflicts with asserting an equal digest after a new undo revision; the
  gate needs to define a content digest or a versioned-equivalence rule.
- **Redo/undo chain replayable:** partial/fail. Studio has `undo()/redo()` for
  body-control snapshots (27 Studio tests pass; undo/redo + reload test). The program
  has no `redo()`; repeated `SuperPersonaProgram::undo` alternates the title (rev 2 base,
  rev 3 changed, rev 4 base) but every step changes the full digest and creates a new
  revision. No general replay chain for other families.
- **Uncommitted preview controls never leak:** pass for the derived preview that exists:
  preview follows committed `body_controls`, does not bump revision/dirty/project bytes,
  is not persisted (`"preview"` absent from JSON), and after a program-only draft edit
  the attached document keeps the prior published value until explicit publish. No
  separate Super Persona uncommitted control buffer exists.

**Smallest fix paths:** add typed minimal `SuperPersonaCommand`s for the missing
families + per-family save/reopen and undo tests; add an editable-state digest (or a
`canonical_digest` over state excluding revision/history); add program-level redo/replay.

## G2-3 — FAIL (unmet precondition atomicity)

**Pass examples:** invalid title leaves snapshot/revision/history unchanged and does not
consume the request id; `BodyControlState::set(ProportionHeight, 99)` →
`BodyControlError::OutOfRange` with no state change; invalid JSON fails open with file
bytes unchanged; publishing with no body controls exits nonzero with boundary project
file bytes unchanged (last good rev 8 still usable). `stale`/undo rejections also leave
snapshots unchanged.

**Fails:** `SuperPersonaError` has no `TopologyMismatch`, `RightsViolation`,
`UnsupportedCapability`, `UnresolvedRefs`, `DeterminismMismatch`, `JobNotApproved`
variants — only `Validation(String)` among precondition-like errors. No commands exist
for topology/source/rights, and the standalone rights module is not wired into
`SuperPersonaProject`/commands. The four named categories (wrong topology, out of range,
unresolved source, limited rights) cannot be exercised atomically.

**Smallest fix path:** add typed section 4.3 error variants and owners that return them
before mutation; wire topology/source-rights preconditions to the new command family and
add one reject-without-state-change + reopen test per category.

## G2-4 — FAIL (source-of-truth invariant)

`grep -c EditorCommand` in `super_persona_session.rs`, `super_persona_preview.rs` and
`persona_studio.rs` returns **0** for all three. No Super Persona scene placement path
exists; Studio docs state the live persona is separate and no scene command is dispatched
from Super Persona. No source-of-truth invariant test exists. Therefore nothing tests
that scene placement is an `EditorCommand` or that no character mutation bypasses the
facade.

**Smallest fix path:** add a Super Persona scene-placement operation that emits an
`EditorCommand` referencing the published project revision, route Studio placement
through it, and test that the scene change/undo goes through the EditorCommand journal
while character state changes only through `SuperPersonaProgram` receipts.

## Evidence

| Run | Result |
| --- | --- |
| [program/CLI tests + g2 probe](logs/G2-r21-super-persona-program-tests-20261221T0938Z.log) | **29 passed**, 0 failed |
| [Studio `--lib super_persona`](logs/G2-r21-editor-super-persona-tests-20261221T0938Z.log) | **27 passed**, 0 failed (186 filtered) |
| [harness `--lib super_persona`](logs/G2-r21-harness-super-persona-tests-20261221T0939Z.log) | **11 passed**, 0 failed (86 filtered) |
| [cross-surface probe](logs/G2-r21-cross-surface-probe-20261221T0942Z.log) | 1 passed (asserts the observed cross-surface gap) |
| [surface inventory](logs/G2-r21-surface-inventory.txt) | 13 command variants; 0 EditorCommand / 0 missing taxonomy terms |
| [audit refresh](logs/G2-r21-audit-refresh-20261221T0943Z.log) | wrote 3 files, `--check` exit 0 |

New tests: `crates/super-persona/tests/g2_edit_probe.rs` (2) and
`crates/foreplay-editor/tests/g2_cross_surface_probe.rs` (1); no production code changed,
no tests deleted/weakened. The new probes assert the current gap behavior, so they pass
while the gate fails. Audit was refreshed because the new test targets changed cargo
metadata.
