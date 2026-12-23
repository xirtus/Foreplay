# G2 — Edit / revision — round 32 candidate PASS receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision).
- **Attempted:** 2026-12-21T16:22:48Z; recorded 16:43:00Z.
- **Result:** **G2 PASS (candidate), signed:false — all four bullets pass.**
  Owner signature is still required. Prior round-30 receipt archived as
  [round 30](G2-edit-receipt-round30.md).
- **Snapshot:** `232bcd89dbc6e7c6fa4ffa3b71ceed23e4cb4c5f6ab58bd57d0697ad289bd442`
  at 16:41:55Z (4,187 files / 0 missing / 765,037,310 B); HEAD `50b75ce` plus
  uncommitted round-32 exposure. Waited for exposure edits (last 16:36:13Z; no
  G2 source change after). Worktree not frozen.
- **Receipt:** [G2-edit-receipt.json](G2-edit-receipt.json) · prior:
  [round 30](G2-edit-receipt-round30.md) · [round 27](G2-edit-receipt-round27.md) ·
  [round 25](G2-edit-receipt-round25.md) · [round 23](G2-edit-receipt-round23.md).

## What changed since round 30

- **Round 31:** `SetCharacterAnimationClip` / `ClearCharacterAnimationClip`
  completed the final §4.3 family (validated named clip receipt from source GLB,
  save/reopen/undo tests). Also added `SetIdentitySculpt` (TopologyMismatch owner),
  `BeginProviderJobSubmission` (JobNotApproved owner), and
  `SuperPersonaProgram::export_character_document(policy)` (actual export
  operation: `SuperPersonaExportReceipt { revision, canonical_digest, asset_ids }`).
- **Round 32:** exposure closed — **CLI 28 `program-*`**, **harness 30
  `super_persona_*` tools**, **Studio 25/25** distinct `SuperPersonaCommand`
  refs now cover all **25** command variants.

## G2-1 — PASS

Round-32 cross-surface probe passed: Studio rev0 → CLI rev1 → harness sees rev1
→ stale open Studio apply/save get typed `StaleRevision` with no state/file
mutation → fresh Studio sees rev1. G2 probe 12 tests include independent opens,
two-thread concurrent save exactly one winner, stale apply/save, undo/redo replay.

## G2-2 — PASS at the gate's minimal-example standard

All eight §4.3 families now have at least one minimal example:

| Family | Minimal command |
| --- | --- |
| source/import | `AttachCharacterDocument` |
| anatomy/identity | `SetBodyControls`, `SetIdentitySculpt`, `SetHumanoitMacro` |
| rig/pose | `SetCharacterFacePose` / `ClearCharacterFacePose` |
| look | `ReplaceLook` |
| groom | `SetCharacterAuthoredGroom` / `ClearCharacterAuthoredGroom` |
| garments | `SetCharacterGarment` / `ClearCharacterGarment` |
| animation | `SetCharacterAnimationClip` / `ClearCharacterAnimationClip` |
| provenance/export | `SetCharacterRightsLedger` / `ClearCharacterRightsLedger` + export operation |

- 25 command variants; all exposed CLI **28** / harness **30 tools** / Studio **25**.
- Save/reopen: animation 2, face pose 2, rights 2, groom 2, garment 2,
  `program_cli` 9, editable-digest/redo 3, G2 probe 12; focused suite **56 passed**
  across 13 binaries. Studio **41**; harness **20**.
- Undo restores `editable_digest` (only top-level revision/parent_revision/edit_log
  excluded); full `canonical_digest` still advances with ledger. Redo/undo replay
  persistent across reopen/branch/stale. Preview never leaks; Studio 41 passed.

**Scope note (not a failure):** this passes the gate's explicit "at least a minimal
valid example" wording. Deeper features remain partial: source/import plans;
anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers; groom
editing; garment layer/seams/grading/fit/cloth simulation; animation retarget/face
curves/playback; provenance notice/export policy/generic publish.

## G2-3 — PASS

All six typed variants now have a command-level or actual export-operation owner:

| Variant | Owner / evidence |
| --- | --- |
| **UnresolvedRefs** | `ReplaceLook` — g2 probe; unresolved look rejected atomically, valid look commits |
| **UnsupportedCapability** | `AttachCharacterDocument` source scope + look capability helper — typed, snapshot unchanged |
| **DeterminismMismatch** | `SetCharacterAuthoredGroom` forged source pin → `SourceChanged` → typed, atomic |
| **TopologyMismatch** | `SetIdentitySculpt` via `validate_identity_sculpt_topology` — mismatched triangles typed/atomic; same request id then succeeds; undo restores |
| **JobNotApproved** | `BeginProviderJobSubmission` via `require_provider_job_approved` + `begin_submission` — Draft typed/atomic; approved → `Submitting`; undo restores |
| **RightsViolation** | `export_character_document(policy)` — missing doc/ledger/unknown licence/non-redistributable typed with snapshot unchanged and no payload; cleared → export receipt |

Out-of-range body controls remain `Validation` atomically via `SetBodyControls`
validation (no distinct OutOfRange variant). RightsViolation is a pure export
**operation**, not a `SuperPersonaCommand`; the export method remains transport-only
at this snapshot. Tests: `g2_edit_probe` 12, `character_document_rights` 3.

## G2-4 — PASS

Studio 41 passed including both scene-placement tests: `EditorCommand::InsertNode`
carries `persona_document` + revision, dispatches via `app.execute_command`, undo
restores scene only; outside-folder/unpublished rejected. Session-memory attach
and InsertNode-only caveats remain.

## Verification (round 32)

| Run | Result |
| --- | --- |
| [focused super-persona](logs/G2-r32-super-persona-program-tests-20261221T1635Z.log) | **56 passed**, 0 failed (13 binaries) |
| [Studio `--lib super_persona`](logs/G2-r32-editor-super-persona-tests-20261221T1636Z.log) | **41 passed** |
| [harness `--lib super_persona`](logs/G2-r32-harness-super-persona-tests-20261221T1638Z.log) | **20 passed** |
| [cross-surface probe](logs/G2-r32-cross-surface-probe-20261221T1639Z.log) | **1 passed** |
| [audit refresh](logs/G2-r32-audit-refresh-20261221T1640Z.log) | 3 files written; `--check` exit 0 |

No full super-persona all-targets run this round. Static evidence:
[G2-r32-inventory.txt](logs/G2-r32-inventory.txt). Previous receipts/logs preserved.
The candidate is unsigned; owner signature is required. No G3 attempt in this task.
