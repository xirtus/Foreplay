# G2 — Edit / revision — round 22 receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision) (lines 662–674).
- **Attempted:** 2026-12-21T10:04:53Z; recorded 10:26:00Z.
- **Result:** **G2 still FAIL** — **G2-1 is repaired and now PASSES**; G2-2, G2-3, G2-4 remain FAIL.
- **Machine-readable:** [G2-edit-receipt.json](G2-edit-receipt.json). Prior round-21 receipt
  (all four fail): [G2-edit-receipt-round21.md](G2-edit-receipt-round21.md) ·
  [G2-edit-receipt-round21.json](G2-edit-receipt-round21.json). Logs: [logs/](logs/).
- **Named snapshot:** `9cde7fdf2ef5209001f3fc3e522e45aec30c52f60f927fbbac7005fbf72df0a6` at
  10:24:35Z (3,984 files / 20 missing / 670,990,567 B), HEAD `91bbef3e`,
  branch `gemini-wip-2026-12-17`, Cargo.lock `fa120d91…dc88`; worktree not frozen.

## G2-1 — PASS (repaired)

- `SuperPersonaProgram` now records the file+revision it was opened from (or last saved to).
- `save()` resolves the destination, takes an **exclusive `File::lock()`** on
  `.super-persona-publication.lock`, reads the on-disk project revision, and writes only when
  it equals the persisted base revision. A mismatch returns typed
  `SuperPersonaError::StaleRevision { expected, actual }` with no write; a successful save
  updates the base revision.
- `apply()` and `undo()` call `check_file_freshness()` before mutating; an already-open rev0
  program therefore cannot apply after another writer has saved rev1.
- **Cross-surface probe (now asserts the repair):** Studio opens rev0 → CLI
  `program-set-title` at 0 succeeds → rev1 → harness `super_persona_show` sees rev1 /
  `"CLI writer"` → already-open Studio `apply_at(0)` returns
  `stale revision: expected 0, actual 1` and is unchanged → Studio `save()` returns
  `could not save Super Persona project: stale revision: expected 0, actual 1` and file bytes
  stay equal → a fresh Studio open reads rev1.
  Log: [G2-r22-cross-surface-probe-…1025Z.log](logs/G2-r22-cross-surface-probe-20261221T1025Z.log).
- **Two independent opens:** after writer 1 saves rev1, writer 2's apply(0) returns
  StaleRevision and its revision/history stay unchanged; its save also returns StaleRevision
  with bytes unchanged. If both apply before either saves, both in-memory receipts exist
  but only the first save succeeds; the second gets StaleRevision expected0 actual1.
  **Concurrent saves** (two threads + Barrier) yield exactly one Ok and one StaleRevision;
  reopened file has rev1 / history len1.
- Receipts on all 13 current commands still pass CLI/Studio/harness; program/CLI 31 passed,
  Studio 28 passed, harness 11 passed, full super-persona 70 passed / 1 ignored.

## G2-2 — FAIL (unchanged)

- Only **13** `SuperPersonaCommand` variants: `SetTitle`, `ReplaceLook`,
  `AttachCharacterDocument`, `SetCharacterControls`, `ClearCharacterDocument`,
  `SetBodyControls`, `ResetBodyControls`, `ClearBodyControls`,
  `PublishBodyControlsToCharacterDocument`, `SetHumanoitMacro`, `ResetHumanoitMacro`,
  `ClearHumanoitMacro`, `PublishHumanoitMacroToCharacterDocument`.
- Missing families: **rig/pose, groom, garments, animation, provenance/export**;
  source/import (only attach character doc), anatomy/identity (only body controls +
  Humanoit macro) and look (only whole `ReplaceLook`) are partial. See
  [round-21 surface inventory](logs/G2-r21-surface-inventory.txt).
- Existing 13-command CLI roundtrip still passes (rev 13, history 13 after reopen).
- **Undo does not restore prior `canonical_digest()`**: the probe shows title restored but
  the full digest differs because revision/parent_revision/edit_log advanced, and spec line
  546 says the document hash covers the revision header. A content digest/equivalence rule is
  needed. Studio undo/redo is body-control-only (28 tests pass); program has no `redo()`.
- Derived preview does not leak: preview is derived from committed body_controls, never
  persisted, and the attached document holds the prior published value until explicit publish.

**Fix paths:** add minimal typed commands for the missing families + save/reopen/undo tests;
add editable-state digest; add program-level redo/replay.

## G2-3 — FAIL (unchanged)

Existing atomic Validation/OutOfRange/missing-body-control rejections pass (unchanged file
bytes, old revision usable). But `SuperPersonaError` has no `TopologyMismatch`,
`RightsViolation`, `UnsupportedCapability`, `UnresolvedRefs`, `DeterminismMismatch` or
`JobNotApproved`; no topology/source/rights commands exist and the rights module is not
wired into the program. **Fix:** add the typed precondition errors and commands; one
reject+reopen test per category.

## G2-4 — FAIL (unchanged)

`EditorCommand` occurrences in `super_persona_session.rs`, `super_persona_preview.rs`,
`persona_studio.rs` are 0; no Super Persona scene placement path or source-of-truth
invariant test exists. **Fix:** scene placement via `EditorCommand` referencing the
published revision + invariant/undo test.

## Round-22 verification

| Run | Result |
| --- | --- |
| [program/CLI/probe](logs/G2-r22-super-persona-program-tests-20261221T1011Z.log) | **31 passed**, 0 failed |
| [Studio `--lib super_persona`](logs/G2-r22-editor-super-persona-tests-20261221T1013Z.log) | **28 passed**, 0 failed (186 filtered) |
| [harness `--lib super_persona`](logs/G2-r22-harness-super-persona-tests-20261221T1014Z.log) | **11 passed**, 0 failed (86 filtered) |
| [cross-surface probe](logs/G2-r22-cross-surface-probe-20261221T1025Z.log) | 1 passed (asserts stale Studio apply/save rejected, file unchanged) |
| [all super-persona targets](logs/G2-r22-super-persona-all-targets-20261221T1015Z.log) | **70 passed**, 0 failed, 1 ignored |
| [audit refresh](logs/G2-r22-audit-refresh-20261221T1024Z.log) | wrote 3 files; `--check` exit 0 |

Round-22 production change is scoped to `crates/super-persona/src/program.rs` (CAS/lock +
freshness check); tests updated in `g2_edit_probe.rs` and `g2_cross_surface_probe.rs`. No
tests were weakened. Round-21 evidence and receipt are preserved.
