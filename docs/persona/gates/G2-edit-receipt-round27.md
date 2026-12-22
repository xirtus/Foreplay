# G2 — Edit / revision — round 27 re-audit receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision) (lines 662–674).
- **Attempted:** 2026-12-21T14:08:20Z; recorded 14:45:00Z.
- **Result:** **G2 still FAIL — 2 of 4 bullets PASS**:
  **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but moved further**, **G2-3 FAIL (partial, moved)**.
  No G3 attempt because G2 did not pass.
- **Receipt:** [G2-edit-receipt.json](G2-edit-receipt.json) · prior:
  [round 25](G2-edit-receipt-round25.md) · [round 23](G2-edit-receipt-round23.md) ·
  [round 22](G2-edit-receipt-round22.md) · [round 21](G2-edit-receipt-round21.md).
- **Named snapshot:** `dbcb08753e6bd6392c3b6b03bbeacb324a492d6c908371a6fff4e683a8f69dc9`
  at 14:44:11Z (4,013 files / 0 missing / 673,407,232 B). HEAD `07f05ad` (round-26 commit)
  plus uncommitted round-27 surface exposure (stable after 14:27Z). Worktree not frozen:
  concurrent non-G2 edits (foreplay-polyamour uv_atlas, foreplay-render precipitation, docs)
  moved the whole-tree digest from `0b2ef762…` (14:38:03Z) to this snapshot; no
  super-persona/editor/harness file changed after 14:27Z before this snapshot.

## What moved since round 25

- **Round 26 groom family:** + `SetCharacterAuthoredGroom` / `ClearCharacterAuthoredGroom`
  (19 command variants now). New public `CharacterGroomReceipt`; `CharacterDocument`
  `validated_authored_groom`, `authored_groom`, `with_revised_authored_groom`; validates
  sidecar paths, bytes, source SHA-256/bytes and decodes the groom. Tests: 2 in
  `character_document_groom.rs` (roundtrip, undo/redo/reopen, source-pin rejection).
- **Round 27 surface closure (uncommitted working tree):** harness now **24
  `super_persona_*` tools** covering all **19** commands; CLI now **22 `program-*`
  subcommands** covering all 19 (adds face-pose, rights-ledger, groom commands); Studio
  now has **19 distinct `SuperPersonaCommand` refs including both groom commands**, a
  groom UI section, and headless UI tests. (Some status docs still say Studio 17/19 —
  stale against this tree; the Studio adoption doc says all 19. Measured directly from
  source + tests below.)
- Round-24/25 work still present: `editable_digest`, persistent program undo/redo,
  `CharacterFacePose`, `Set/ClearCharacterRightsLedger`, export gate.

## G2-1 — PASS

Round-27 cross-surface probe passed: Studio opens rev0 → CLI `program-set-title` rev1 →
harness sees rev1 → already-open Studio stale apply/save get typed `StaleRevision` with
no state/file mutation → fresh Studio reads rev1. G2 probe 10 tests pass (incl. two
independent opens, two-thread concurrent save exactly one winner).
Log: [G2-r27-cross-surface-probe-…1434Z.log](logs/G2-r27-cross-surface-probe-20261221T1434Z.log).

## G2-2 — FAIL (moved further)

| Subcheck | Result | Evidence |
| --- | --- | --- |
| every §4.3 family minimal example | **FAIL: garments + animation absent** | 19 variants; groom now a minimal validated attach/clear slice. Still partial: source/import (only `AttachCharacterDocument`), anatomy/identity (body controls + Humanoit macro), look (whole-spec `ReplaceLook`), provenance/export (rights ledger only; no notice/export policy/generic publish), groom (no guide/strand/width/color/group/LOD/collision/cards editing) |
| surface exposure all 19 | **PASS (round 27)** | harness **24 tools**, CLI **22** subcommands, Studio **19/19** refs + groom UI tests. Harness 15 passed, Studio 37 passed |
| commands survive save/reopen | **PASS** | `character_document_groom` 2; `character_document_face_pose` 2; `character_document_rights` 2; `program_editable_digest_redo` 3; `g2_edit_probe` 10; focused suite **47 passed** (11 binaries, `program_cli` 7) |
| undo restores prior canonical digest | **PASS via editable_digest** | content digest excludes only top-level revision/parent_revision/edit_log; undo/redo/Groom tests assert digest restoration; all-fields canonical_digest still advances |
| redo/undo chain replayable | **PASS** | persistent stacks; multi-step undo, reopen bottom → redo, branch clear, stale CAS; groom/facepose/rights tests cover undo/redo |
| uncommitted preview never leaks | **PASS** | derived preview only from committed body_controls, not persisted; Studio 37 passed |

**Exact remaining G2-2:** add **garment** (outfit/layer/seams/grading/fit/cloth) and
**animation** (clip/retarget/curves) command families. Above partial families remain
partial (source import plan/override/remove; anatomy measurements/sculpt/asymmetry/blend;
per-field look; groom editing beyond attach/clear; provenance notice/export policy/generic
publish). Optional doc sync: status summary says Studio 17/19 while current tree is 19/19.

## G2-3 — FAIL (partial; DeterminismMismatch now command-level)

| Variant | Level | Evidence |
| --- | --- | --- |
| **UnresolvedRefs** | command-level atomic | `ReplaceLook` against `project.plan`; MC Tina external Black override → typed, snapshot unchanged; removing override → rev1 |
| **UnsupportedCapability** | command-level attach + look helper | `AttachCharacterDocument` SourcePath `../escape.glb` → typed, snapshot unchanged; `check_look_setting_capability` maps LookImportReport unsupported fields |
| **DeterminismMismatch** | **command-level atomic now (round 26)** | `SetCharacterAuthoredGroom` with forged `source_sha256` → `CharacterDocumentError::SourceChanged` → typed `DeterminismMismatch`; snapshot/revision/history unchanged, request id reusable (character_document_groom.rs ~375–395); helper `require_canonical_digest` remains |
| **RightsViolation** | state-backed export gate | `Set/ClearCharacterRightsLedger` store a validated `CharacterDocument.rights_ledger`; `gate_character_redistributable_export(policy)` returns typed RightsViolation for missing doc/ledger, unknown licence or UserProjectOnly; undo/redo/reopen/stale/malformed-ledger tests pass |
| **TopologyMismatch** | helper only | `validate_identity_sculpt_topology` via real `PersonaMorphSpace::add_sculpt`; no morph/sculpt command owns it |
| **JobNotApproved** | helper only | `require_provider_job_approved(ProviderJobLedger,id)`: Draft → typed; after approve passes; no provider-job command |

**Exact remaining G2-3:** no command-level path for **TopologyMismatch** or
**JobNotApproved**; `RightsViolation` is a state-backed export gate but there is still
**no export command to refuse atomically**; out-of-range is `BodyControlError`/Validation.
Add command owners for wrong topology/job approval/rights export with reject → snapshot
unchanged → reopen last-good tests.

## G2-4 — PASS

Still passing in Studio suite 37: `scene_placement_command` → `EditorCommand::InsertNode`
with `persona_document` + `persona_document_revision`; dispatched via `app.execute_command`;
undo/redo restores scene only; program/document unchanged; outside-folder/unpublished
rejected. Tests: `super_persona_session::tests::scene_placement_command_pins_the_attached_character_document_revision`;
`persona_studio::tests::studio_super_persona_scene_placement_is_editor_command_and_keeps_character_state`.
Caveats: attach path session-memory only; InsertNode only; legacy live Studio separate.

## Round-27 verification (with limits)

| Run | Result |
| --- | --- |
| [focused super-persona](logs/G2-r27-super-persona-program-tests-20261221T1420Z.log) | **47 passed**, 0 failed (11 binaries) |
| [Studio `--lib super_persona`](logs/G2-r27-editor-super-persona-tests-20261221T1430Z.log) | **37 passed**, 0 failed (187 filtered) |
| [harness `--lib super_persona`](logs/G2-r27-harness-super-persona-tests-20261221T1433Z.log) | **15 passed**, 0 failed (86 filtered) |
| [cross-surface probe](logs/G2-r27-cross-surface-probe-20261221T1434Z.log) | 1 passed |
| [audit refresh](logs/G2-r27-audit-refresh-20261221T1438Z.log) | **failed, unrelated**: concurrent `foreplay-polyamour` added uncached `foil-core` git dep; `cargo metadata --offline` fails so audit cannot refresh |

No full super-persona all-targets run this round. Static inventory:
[G2-r27-inventory.txt](logs/G2-r27-inventory.txt). No source code changed by this audit;
evidence from current tree; previous receipts/logs preserved. `dbcb…` snapshot was taken
before the inventory/log writes (those live under excluded `docs/persona/gates/`).
