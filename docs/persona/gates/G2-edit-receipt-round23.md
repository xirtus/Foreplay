# G2 — Edit / revision — round 23 receipt

- **Spec:** [super-persona.md §5 G2](../super-persona.md#g2--edit--revision) (lines 662–674).
- **Attempted:** 2026-12-21T10:26:13Z; recorded 10:44:00Z.
- **Result:** **G2 still FAIL** — **G2-1 PASS**, **G2-4 PASS (re-audited)**; **G2-2 FAIL (unchanged)**; **G2-3 FAIL but partially implemented**.
- **Receipts:** [G2-edit-receipt.json](G2-edit-receipt.json) · prior rounds:
  [round 22](G2-edit-receipt-round22.md) · [round 21](G2-edit-receipt-round21.md). Logs: [logs/](logs/).
- **Named snapshot:** `90bf5f1158d65551a3ef8776688363955e6ecc263f0806e25bebb5a5c7a1e739` at
  10:42:56Z (3,986 files / 20 missing / 671,047,118 B), HEAD `91bbef3e`,
  branch `gemini-wip-2026-12-17`, Cargo.lock `fa120d91…dc88`; worktree not frozen.

## G2-1 — PASS (round-22 file CAS; re-run holds)

Round-22 exclusive publication lock + on-disk revision compare + freshness in `apply`/`undo`
still works. Round-23 cross-surface probe passes: Studio rev0 → CLI rev1 → harness sees
rev1 → already-open Studio stale apply/save rejected with no file mutation → fresh Studio
reads rev1. Program/CLI/g2 probe **37 passed**; cross-surface **1 passed**.
Log: [G2-r23-cross-surface-probe-…1043Z.log](logs/G2-r23-cross-surface-probe-20261221T1043Z.log).

## G2-4 — PASS (re-audited round-22 Studio implementation)

- `SuperPersonaSession::scene_placement_command(&IrScene, scene_file)` builds
  `EditorCommand::InsertNode` with `persona_document` (portable relative path) +
  `persona_document_revision`; `consume_super_persona_scene_placement` dispatches via
  `app.execute_command` (normal journal).
- Studio suite **31 passed** including
  `super_persona_session::tests::scene_placement_command_pins_the_attached_character_document_revision`
  and `persona_studio::tests::studio_super_persona_scene_placement_is_editor_command_and_keeps_character_state`.
  Tests assert: building does not mutate scene, program snapshot and CharacterDocument bytes
  are unchanged; undo removes / redo restores the node (program unchanged); documents
  outside the scene folder and unpublished revisions are refused; scene text roundtrips
  the pinned references.
- Caveats (not blocking): `character_document_path` is session-memory only — re-attach after
  reopen; only `InsertNode`; legacy live Studio remains separate.
Log: [G2-r23-editor-super-persona-tests-…1032Z.log](logs/G2-r23-editor-super-persona-tests-20261221T1032Z.log).

## G2-2 — FAIL (unchanged; no families added this round)

Only 13 `SuperPersonaCommand` variants; no rig/pose, groom, garments, animation or
provenance/export; source/import, anatomy/identity and look partial. Existing 13-command
CLI roundtrip passes; undo still restores title but not the prior full `canonical_digest()`
(revision/parent/edit_log advanced); program has no redo/replay. Derived preview no-leak
passes. **Remaining:** add minimal typed commands for the missing families, an
editable-state digest, and program-level redo/replay.

## G2-3 — FAIL (partial: six typed variants, real owners added)

`SuperPersonaError` now has all six typed variants:
`TopologyMismatch`, `RightsViolation`, `UnsupportedCapability`, `UnresolvedRefs`,
`DeterminismMismatch`, `JobNotApproved`. Each has a real rejecting path using existing data:

| Variant | Wiring / evidence | Level |
| --- | --- | --- |
| **UnresolvedRefs** | `ReplaceLook` calls `unresolved_look_texture_warnings(plan, look)`; MC Tina look's `/Engine/EngineResources/Black.Black` override → typed error, snapshot/revision/history unchanged; removing `Body_Underwear_Mask` lets the same look commit rev1 | **command-level, atomic** |
| **UnsupportedCapability** | `character_validation_error` maps `CharacterDocumentError::SourcePath` (relative_path `../escape.glb`) → typed error, snapshot unchanged/rev0; `check_look_setting_capability` maps `LookImportReport` unsupported fields (`eyes_settings`) → typed error; active `skin_settings.freckles.density` passes | command-level (attach) + helper |
| **RightsViolation** | `SuperPersonaProgram::gate_redistributable_export(policy, ledger)` + `From<RightsPolicyError>`: allowed ledger returns ids; unknown licence / UserProjectOnly → typed error | helper only |
| **TopologyMismatch** | `validate_identity_sculpt_topology` (new foreplay-persona array entry point → `PersonaMorphSpace::add_sculpt`): valid passes; reordered triangles / short sculpt → typed error | helper only |
| **DeterminismMismatch** | `require_canonical_digest(expected)`: wrong digest → typed error; plus `SourceChanged` mapping in `character_validation_error` | helper only |
| **JobNotApproved** | `require_provider_job_approved(ProviderJobLedger, id)`: Draft → typed error; after `approve` passes; unknown → Validation | helper only |

6 new tests in `g2_edit_probe` (10 total) cover all paths; all 10 pass. Existing atomic
Validation/out-of-range/missing-dependency paths still pass.

**Still missing for G2-3 PASS:** mutating command families that own topology, rights,
determinism and provider-job preconditions — currently those four are facade helpers only
(no `SuperPersonaCommand` accepts a morph/topology, rights/export or provider job). Need a
command-level reject → snapshot unchanged → reopen last-good revision test for wrong
topology and limited rights; `UnsupportedCapability` look-field and `UnresolvedRefs` only
cover look/source refs. Add these when the G2-2 family commands land.

## Round-23 verification

| Run | Result |
| --- | --- |
| [program/CLI/g2 probe](logs/G2-r23-super-persona-program-tests-20261221T1034Z.log) | **37 passed**, 0 failed (g2 probe 10) |
| [Studio `--lib super_persona`](logs/G2-r23-editor-super-persona-tests-20261221T1032Z.log) | **31 passed**, 0 failed (186 filtered) |
| [harness `--lib super_persona`](logs/G2-r23-harness-super-persona-tests-20261221T1034Z.log) | **11 passed**, 0 failed (86 filtered) |
| [all super-persona targets](logs/G2-r23-super-persona-all-targets-20261221T1034Z.log) | **76 passed**, 0 failed, 1 ignored |
| [cross-surface probe](logs/G2-r23-cross-surface-probe-20261221T1043Z.log) | 1 passed |
| [identity_morph test](logs/G2-r23-foreplay-persona-identity-morph-20261221T1042Z.log) | 1 passed (263 filtered) |
| [audit check](logs/G2-r23-audit-check-20261221T1043Z.log) | exit 0, up to date |

Static wiring inventory: [G2-r23-precondition-inventory.txt](logs/G2-r23-precondition-inventory.txt).
Round-23 changes: six typed variants + real anchors in
`crates/super-persona/src/project.rs`, `program.rs`, `rights.rs`; new
`foreplay_persona::identity_morph::validate_identity_sculpt_topology`; six new G2 tests.
No command families added; no tests weakened.
