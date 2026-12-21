# G2 — Edit / revision — round 30 re-audit receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision).
- **Attempted:** 2026-12-21T15:42:54Z; recorded 15:57:00Z.
- **Result:** **G2 still FAIL — 2 of 4 bullets PASS**:
  **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but moved further**, **G2-3 FAIL (unchanged from round 27)**.
  **No `signed:false` candidate pass issued.**
- **Receipt:** [G2-edit-receipt.json](G2-edit-receipt.json) · prior:
  [round 27](G2-edit-receipt-round27.md) · [round 25](G2-edit-receipt-round25.md) ·
  [round 23](G2-edit-receipt-round23.md) · [round 22](G2-edit-receipt-round22.md).
- **Named snapshot:** `607b762b8cf153761eedd637fadf36672927299b593d62e4f9be2dbd17355350`
  at 15:55:59Z (4,057 files / 0 missing / 722,257,928 B). HEAD `d73c360` (round 28–29
  garment commits) plus uncommitted round-30 garment exposure (edited 15:43–15:48Z, stable
  through test runs). Worktree not frozen; unrelated files moved the tree digest during
  the audit (`361401f9…` at 15:48:50Z → `607b762b…`).

## What moved since round 27

- **Garment family (rounds 28–29):** `CharacterDocument.garments` plus
  `SetCharacterGarment { garment }` / `ClearCharacterGarment { garment_id }` → **21
  command variants**. Validated attachment receipts pin garment id, portable `.glb` path,
  SHA-256 and bytes; bounded GLB read checks self-contained glTF 2.0 single embedded
  buffer, non-empty skins, POSITION/JOINTS_0/WEIGHTS_0 + indices; up to 64 attachments;
  undo/redo/save/reopen and digest covered. This is attachment only — no layer order/seams/
  grading/fit/cloth params, simulation or renderer binding.
- **Round-30 exposure (uncommitted current tree):** garment commands now exposed in
  **CLI 24 `program-*`** subcommands, **harness 26 `super_persona_*` tools**, and
  **Studio 21/21** distinct `SuperPersonaCommand` refs including Set/ClearCharacterGarment.
- Round-24–27 work remains: editable_digest, persistent undo/redo, CharacterFacePose,
  rights ledger, groom family, all-19 prior surfaces.

## G2-1 — PASS

Cross-surface probe: Studio rev0 → CLI rev1 → harness sees rev1 → open Studio stale
apply/save get typed StaleRevision with no state/file mutation → fresh Studio rev1.
G2 probe 10 tests pass (independent opens, two-thread concurrent save exactly one winner).
Log: [G2-r30-cross-surface-probe-…1555Z.log](logs/G2-r30-cross-surface-probe-20261221T1555Z.log).

## G2-2 — FAIL (moved further)

| Subcheck | Result | Evidence |
| --- | --- | --- |
| every §4.3 family minimal example | **FAIL: animation family absent** | 21 variants. Round-27 "garment absent" superseded: garment now minimal validated set/clear. Remaining partial: source/import only AttachCharacterDocument; anatomy/identity body controls + Humanoit macro; look whole ReplaceLook; groom validated attach/clear only; garment attachment receipt only; provenance/export rights ledger only |
| surface exposure all 21 | **PASS (round 30)** | harness **26 tools**, CLI **24** subcommands, Studio **21/21** refs incl. garment; harness 17 passed, Studio 39 passed |
| commands survive save/reopen | **PASS** | `character_document_garment` 2 (validated attachment roundtrip + program set/clear atomic/undo/redo/reopen); groom 2; face pose 2; rights 2; digest/redo 3; g2 probe 10; `program_cli` 8; focused **50 passed** across 12 binaries |
| undo restores prior canonical digest | **PASS via editable_digest** | editable content digest excludes only top-level revision/parent_revision/edit_log; undo/redo restore it; garment test asserts digest returns on undo; all-fields canonical_digest still advances |
| redo/undo chain replayable | **PASS** | persistent stacks, reopen/branch/stale; garment set/clear tests exercise undo/redo |
| uncommitted preview never leaks | **PASS** | derived preview from committed body_controls, not persisted; Studio 39 passed |

**Exact remaining G2-2:** only **animation** family has no command. Other families retain
known partial depth: source/import (add source / import plan override / remove source),
anatomy/identity (measurements/locks/regional sculpt/asymmetry/head-body blend), look
(per-field skin layers, accents, freckles, makeup, eye/teeth, nails, wetness, texture
override), groom (guide/strand/width/colour/group/LOD/collision/cards), garment (layer
order, seams, grading, fit target, cloth params, sim/render binding), provenance/export
(notice/consent, export policy, generic publish).

## G2-3 — FAIL (partial; unchanged)

| Variant | Level | Evidence |
| --- | --- | --- |
| UnresolvedRefs | command-level atomic | ReplaceLook against project.plan |
| UnsupportedCapability | command-level attach + look helper | AttachCharacterDocument SourcePath; check_look_setting_capability |
| DeterminismMismatch | command-level atomic (round 26) | SetCharacterAuthoredGroom forged source pin → SourceChanged → typed, atomic |
| RightsViolation | state-backed export gate | Set/ClearCharacterRightsLedger → document ledger; gate_character_redistributable_export returns typed; no export command |
| TopologyMismatch | **helper only** | validate_identity_sculpt_topology via PersonaMorphSpace::add_sculpt |
| JobNotApproved | **helper only** | require_provider_job_approved(ProviderJobLedger,id) |

**Exact remaining G2-3:** command-level owners for **TopologyMismatch** and
**JobNotApproved**; an **export command** that atomically refuses with RightsViolation;
out-of-range remains `BodyControlError`/Validation. Add reject → snapshot unchanged →
reopen last-good tests per category.

## G2-4 — PASS

Studio suite 39 passed; EditorCommand::InsertNode placement still verified by both placement
tests (program/document unchanged; scene undo/redo only; outside-folder/unpublished refused).

## Round-30 verification

| Run | Result |
| --- | --- |
| [focused super-persona](logs/G2-r30-super-persona-program-tests-20261221T1551Z.log) | **50 passed**, 0 failed (12 binaries) |
| [Studio `--lib super_persona`](logs/G2-r30-editor-super-persona-tests-20261221T1554Z.log) | **39 passed**, 0 failed |
| [harness `--lib super_persona`](logs/G2-r30-harness-super-persona-tests-20261221T1554Z.log) | **17 passed**, 0 failed |
| [cross-surface probe](logs/G2-r30-cross-surface-probe-20261221T1555Z.log) | **1 passed** |
| [audit refresh](logs/G2-r30-audit-refresh-20261221T1556Z.log) | wrote 3 files; `--check` exit 0 |

No full super-persona all-targets run this round. Static inventory:
[G2-r30-inventory.txt](logs/G2-r30-inventory.txt). No source code changed by this audit;
previous receipts/logs preserved. G3 was not attempted (G2 still fails; lead said no need).
