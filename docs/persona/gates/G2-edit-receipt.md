# G2 — Edit / revision — round 25 re-audit receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision) (lines 662–674).
- **Attempted:** 2026-12-21T12:51:33Z; recorded 13:37:00Z.
- **Result:** **G2 still FAIL — 2 of 4 bullets PASS**:
  **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but moved**, **G2-3 FAIL (partial, moved)**.
- **Receipts:** [G2-edit-receipt.json](G2-edit-receipt.json) · prior rounds:
  [round 23](G2-edit-receipt-round23.md) · [round 22](G2-edit-receipt-round22.md) ·
  [round 21](G2-edit-receipt-round21.md). Logs: [logs/](logs/).
- **Named snapshot:** `afc07bc0efb31ebe18292199b45fcf758b93565c5b3f8b90dc81ff3d9bf9e29a`
  at 13:35:57Z (3,993 files / 0 missing / 671,243,571 B), HEAD `91bbef3e`,
  branch `gemini-wip-2026-12-17`, Cargo.lock `fa120d91…dc88`; worktree not frozen.
  (An earlier mid-audit digest `07622890…b19d` is kept in `logs/G2-r25-tree-digest.txt`;
  the audit refresh changed generated files.)

## What moved since round 23

Audited the current tree, which includes both the round-24 work and round-25
rights-ledger additions:

- **editable_digest**: `SuperPersonaProject::editable_digest()` / `SuperPersonaProgram::editable_digest()`
  = SHA-256 of compact JSON with **only** top-level `revision`, `parent_revision`, `edit_log`
  removed; `canonical_digest()` still covers everything.
- **Program redo stacks**: persistent undo/redo stacks rebuilt from the edit log on open;
  `undo()`/`redo()` create new monotonic revisions, can_undo/can_redo, CAS/freshness apply,
  new command clears redo branch, `NothingToUndo`/`NothingToRedo`, `SuperPersonaChange::Redo`.
- **CharacterFacePose**: `Neutral/Blink/Smile/JawOpen` presets + `SetCharacterFacePose` /
  `ClearCharacterFacePose` commands (real 263-entry weights via `PersonaFacePose`).
- **Rights ledger (round 25, also on this snapshot)**: optional `CharacterDocument.rights_ledger`,
  `RightsLedger::validate`, `with_revised_rights_ledger`, `publish_rights_ledger`,
  `SetCharacterRightsLedger` / `ClearCharacterRightsLedger`, and
  `gate_character_redistributable_export(policy)` returning typed `RightsViolation`.
- **Command count: 17** (15 at round 24; +2 rights-ledger). The four new commands are
  **core-only** — 0 occurrences in `program_cli.rs`, `super_persona_mcp.rs`,
  `super_persona_session.rs`, `persona_studio.rs` (CLI/harness still expose the 13 old commands).

## G2-1 — PASS

Unchanged and rechecked: round-25 cross-surface probe passes (Studio rev0 → CLI rev1 →
harness sees rev1 → open Studio stale apply/save rejected with no state/file mutation →
fresh Studio sees rev1). G2 probe includes independent opens and a two-thread concurrent
save race (exactly one winner). Program suite 42 passed, 0 failed.
Log: [G2-r25-cross-surface-probe-…1305Z.log](logs/G2-r25-cross-surface-probe-20261221T1305Z.log).

## G2-2 — FAIL (moved)

| Subcheck | Result | Evidence |
| --- | --- | --- |
| every §4.3 command family minimal example | **FAIL** (3 families absent) | 17 variants now; `CharacterFacePose` provides minimal named-preset rig/pose; `Set/ClearCharacterRightsLedger` provides minimal provenance/rights record. Still **no groom, garments, animation**; source/import only `AttachCharacterDocument`; anatomy/identity only body controls + Humanoit macro; look only whole `ReplaceLook`; provenance/export only rights ledger (no notice/export policy/generic publish) |
| current commands survive save/reopen | **PASS** | `program_editable_digest_redo` 3, `character_document_face_pose` 2, `character_document_rights` 2 tests pass; older 13-command CLI roundtrip still passes; all-targets 83 passed/1 ignored |
| undo restores prior canonical digest | **PASS via `editable_digest`** | undo restores editable content digest exactly; redo restores after-change digest; 3 tests independently recompute it (excludes only top-level revision/parent_revision/edit_log, keeps `character_document` whole). Literal all-fields `canonical_digest` still changes with the ledger |
| redo/undo chain replayable | **PASS** | persistent undo/redo stacks: 3-edit undo walk, reopen at bottom with can_redo, redo 3 steps, branch clear, stale CAS untouched, second reopen still redo; tests pass |
| uncommitted preview never leaks into publish | **PASS** (unchanged) | derived preview follows committed body_controls, not persisted; Studio 33 passed |

**Exact remaining G2-2 scope:** add minimal commands for **groom, garments, animation** and
complete the partial families (source import plan/override/remove, anatomy measurements/
locks/sculpt/asymmetry/blend, per-field look, provenance notice/export policy/generic
publish); expose the 4 new face-pose/rights commands in CLI/harness/Studio (currently
core-only). Optional naming: the content digest is `editable_digest`, while
`canonical_digest` remains the all-fields digest.

## G2-3 — FAIL (partial, moved)

All six typed variants exist. Current wiring:

| Variant | Level | Evidence |
| --- | --- | --- |
| **UnresolvedRefs** | command-level atomic | `ReplaceLook` validates look texture overrides against `project.plan`; MC Tina external Black override → typed error, snapshot unchanged; remove `Body_Underwear_Mask` → commit rev1 |
| **UnsupportedCapability** | command-level (attach) + helper | `AttachCharacterDocument` with `SourcePath ../escape.glb` → typed, snapshot unchanged; `check_look_setting_capability` maps `LookImportReport` unsupported fields → typed; active freckles.density passes |
| **RightsViolation** | state-backed export precondition gate | **round 25:** `Set/ClearCharacterRightsLedger` store a validated ledger on CharacterDocument; `gate_character_redistributable_export(policy)` reads current document ledger → typed RightsViolation for no doc/no ledger/unknown licence/UserProjectOnly. Tests cover save/reopen, undo/redo gate follow-through, stale/idempotent, malformed-ledger atomic Validation rejection. No export command exists to atomically reject |
| **TopologyMismatch** | helper only | `validate_identity_sculpt_topology` backed by real `PersonaMorphSpace::add_sculpt` → typed for reordered triangles/short sculpt; no anatomy/sculpt command |
| **DeterminismMismatch** | helper only | `require_canonical_digest(wrong)` → typed; `SourceChanged` mapping |
| **JobNotApproved** | helper only | `require_provider_job_approved(ProviderJobLedger,id)`: Draft → typed; after approve passes; unknown → Validation; no provider-job command |

**Exact remaining G2-3:** only `UnresolvedRefs` and `UnsupportedCapability` (attach source
scope) are mutating-command-level precondition rejections with no-mutation tests. Rights is
a state-backed export gate but there is no export command to refuse atomically. Topology,
determinism and provider-job approval are facade helpers only; out-of-range remains
`BodyControlError`/Validation (no typed command-level path). Need the missing command
families plus command-level reject → snapshot unchanged → reopen last-good tests for each
category.

## G2-4 — PASS (re-audited in round 23; still verified)

`SuperPersonaSession::scene_placement_command` → `EditorCommand::InsertNode` with
`persona_document` + `persona_document_revision`; `consume_super_persona_scene_placement`
dispatches via `app.execute_command`; undo/redo restores scene only; program snapshot and
CharacterDocument bytes unchanged; outside-folder/unpublished revision rejected. Studio
suite 33 passed including both placement tests. Caveats: attach path session-memory only;
InsertNode only; legacy live Studio separate.

## Round-25 verification

| Run | Result |
| --- | --- |
| [program/CLI/new digest-redo/face-pose/g2 probe](logs/G2-r25-super-persona-program-tests-20261221T1252Z.log) | **42 passed**, 0 failed |
| [character_document_rights](logs/G2-r25-character-document-rights-20261221T1335Z.log) | **2 passed**, 0 failed |
| [Studio `--lib super_persona`](logs/G2-r25-editor-super-persona-tests-20261221T1305Z.log) | **33 passed**, 0 failed |
| [harness `--lib super_persona`](logs/G2-r25-harness-super-persona-tests-20261221T1305Z.log) | **11 passed**, 0 failed |
| [all super-persona targets](logs/G2-r25-super-persona-all-targets-20261221T1312Z.log) | **83 passed**, 0 failed, 1 ignored |
| [cross-surface probe](logs/G2-r25-cross-surface-probe-20261221T1305Z.log) | 1 passed |
| [audit refresh](logs/G2-r25-audit-refresh-20261221T1336Z.log) | wrote 3 files; `--check` exit 0 |

Static wiring inventory: [G2-r25-inventory.txt](logs/G2-r25-inventory.txt).
No source code changed by this receipt update (no new tests added); evidence is from the
current tree. No evidence deleted.
