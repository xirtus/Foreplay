# Super Persona status

**Snapshot:** 2026-12-21 **07:38 CST**, round-26 status refresh (after round-25
G2 re-audit). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. G2 was re-audited in round 25 and
is still FAIL, 2 of 4 PASS:** **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but
moved**, **G2-3 FAIL (partial, moved)**. Round-25 adds the **rights-ledger
command family** (2 commands → **17 command variants total** in core). Round
24’s editable digest, persistent program undo/redo and face-pose commands are
now covered by that audit: many G2-2 subchecks pass, but “every §4.3 family”
still fails for **groom, garments, animation** and partial families. G2-3 is
still partial: rights now has a state-backed export gate but no export command
to refuse atomically; topology/determinism/provider-job remain helper-only.

**All four new commands are core-only** at this snapshot: no occurrences in
CLI, harness/MCP, Studio session or persona_studio; CLI/harness still expose
the original 13. No G2 candidate pass, no G3–G8 receipt, no signed gate,
parity, or release-clearance claim.

## Evidence and test counts (reported round 26)

| Check | Result | Scope |
| --- | ---: | --- |
| `super-persona --all-targets` | **83 passed, 0 failed, 1 ignored** | round-25 G2 run |
| `foreplay-editor --lib super_persona` | **33 passed** | round-25 G2 run (macro preview) |
| `foreplay-harness --lib super_persona` | **11 passed** | round-25 G2 run |
| G2 program/CLI/new tests/probe | **42 passed** | round-25 G2 run |
| `character_document_rights` | **2 passed** | round-25 rights-ledger tests |
| G2 cross-surface probe | **1 passed** | round-25 CAS/lock recheck |
| G2 audit check | exit 0 up to date | round-25 |
| `foreplay-editor --lib persona` | **65 passed, 7 ignored** | last recorded (round 23) |
| `foreplay-editor --lib super_persona_session` | **14 passed** | last recorded (round 23; round24 added one macro test) |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded; not rerun round 25 |
| `foreplay-harness` | **96 full / 11 `super_persona` / 18 tools** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

The one ignored super-persona test is the fixture-gated Humanoit handoff case.
G0 snapshot counts remain persona all-targets 274/0/7 (library252/7),
super-persona62/1, assets86, licence-boundary1, Python rights18. No full
foreplay-persona all-target rerun is claimed for round 25.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (round-25 re-audit)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 25, snapshot `afc07bc0…` (3,993 files,0 missing,13:35:57Z; not frozen),
FAIL signed false; round23/22/21 receipts preserved.

- **G2-1 PASS:** lock/CAS/freshness rechecked; cross-surface stale apply/save
  rejected with no state/file mutation; one concurrent winner.
- **G2-4 PASS:** re-audited round23; EditorCommand::InsertNode placement pins
  doc+revision, execute_command journal, undo/redo, invariant tests; attach
  path session-memory only, InsertNode only, legacy live path separate.
- **G2-2 FAIL but moved:** **17 command variants**. Subchecks now PASS: current
  commands survive save/reopen; undo restores prior `editable_digest`
  (content digest, not all-fields canonical digest); redo/undo chain replayable
  across reopen/branches; preview non-leak. The “minimal example for every
  §4.3 family” check still FAILS: **groom, garments, animation absent**;
  source/import only AttachCharacterDocument (no import plan/override/remove);
  anatomy only body controls+Humanoit macro; look only whole ReplaceLook;
  provenance only the rights ledger (no notice/export policy/generic publish).
- **G2-3 FAIL partial moved:** all six typed variants exist. Command-level
  atomic: `UnresolvedRefs` (ReplaceLook) and `UnsupportedCapability`
  (AttachCharacterDocument SourcePath; look-capability helper). **Round-25
  RightsViolation:** `Set/ClearCharacterRightsLedger` store a validated ledger
  on the document; `gate_character_redistributable_export` refuses
  missing/unknown/UserProjectOnly with typed error — state-backed export gate,
  but **no export command** exists to reject atomically. TopologyMismatch,
  DeterminismMismatch and JobNotApproved remain facade helpers only; no
  command families own them. Out-of-range is BodyControlError/Validation.
- No G2 candidate pass; no G3–G8 receipt.

### Round-24/25 command and provenance details

- **Editable digest:** SHA-256 of compact project JSON minus only top-level
  `revision`, `parent_revision`, `edit_log`; covers every other field including
  embedded `character_document` (whole snapshot incl its own revision).
  `canonical_digest()` is unchanged and still covers ledger metadata.
- **Program undo/redo:** persistent stacks rebuilt from edit log on open;
  undo/redo commit new monotonic revisions with CAS/freshness; new command
  clears redo; multi-step walks; save/reopen/branch/stale tested.
- **CharacterFacePose:** Neutral/Blink/Smile/JawOpen optional document field,
  Set/ClearCharacterFacePose; maps to existing 263-entry PersonaFacePose
  weights. Named presets only, not skeletal/skinned pose.
- **Rights ledger (round25):** optional `CharacterDocument.rights_ledger`;
  `RightsLedger::validate` rejects invalid asset ids/key mismatch (unknown
  licence stored but gate-refused); `with_revised_rights_ledger`,
  `publish_rights_ledger`; `SetCharacterRightsLedger` /
  `ClearCharacterRightsLedger`; `gate_character_redistributable_export`
  returns typed RightsViolation for missing doc/ledger/unknown/UserProjectOnly.
  Ledger records consent/notice ids without validating their meaning. Pure
  precondition; not automatically invoked by save/CLI/exporter.
- **Core-only new commands:** four new variants (2 face-pose, 2 rights-ledger)
  have zero occurrences in `program_cli.rs`, `super_persona_mcp.rs`,
  `super_persona_session.rs`, `persona_studio.rs`. CLI/harness still cover the
  13 old commands; no new exposure this snapshot. 15 core variants at round24
  →17 now; CLI/harness/Studio surface unchanged for these four.

## Verified now (previous round-24 facts retained)

- **Studio wgpu macro preview wired:** 29-control macro → MhrStaticModel 18,439
  LOD1 → validated GLB-order19,455 (36,874 triangles; max rest error8.57e-7m)
  → Clay/Skin 768²; 33 super_persona tests; env-gated local NPZ; rest-only, no
  pose correctives/skinning/animation; independent of body_controls, no
  macro-document agreement line.
- **Hair LOD1 compact tier:** Studio `--hair-look subdiv=1` keeps68,005
  curves, halves packed segments to3,047,186 and memory292,529,856 exact /
  402,653,184 cap, ~6.09M tris; spec8.2516→8.2122, mask−0.29%, hairline63/97;
  hash6283814a…, default unchanged. Studio-only; Player already1 subdivision;
  curve-budget tiers rejected. H06 stays opt-in.
- **Cloth:** best full synthetic candidate35/121 fail/35flips; strain-only33;
  area-only no candidate; defaults unchanged; no true gait clip.
- **ANSUR/static/face:** refit improves P90/stature but A3 fails; mhr_static
  69/69 rest parity, unwired; v16 gates green, v18 iris opt-in; no parity.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4 after round25** — fix and
   re-audit:
   - **G2-2:** add minimal typed commands for **groom, garments, animation**;
     complete source/anatomy/look/provenance; expose the four new variants in
     CLI/harness/Studio. (Editable digest + program redo now pass the audit.)
   - **G2-3:** make RightsViolation refuse via an actual export command; wire
     topology/determinism/provider-job through owning command families with
     atomic reject→unchanged→reopen tests.
   Then G3–G8. Release P0 open.
2. **Cloth generality:** round22 best35/121/35 flips; no adopted solver; no
   true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI + Studio macro preview wired (33 tests), but
   rest-only/no pose correctives/no body-controls agreement; ANSUR A3 fails
   despite refit; need pose correctives, landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision; LOD1 compact tier halves
   segments/memory near-losslessly but Studio-only; no cards/physics/groom
   editor/broad styles/UE parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full commands, rights ledger,
   broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round23/25).
- [body-controls.md](body-controls.md): program integration “not wired”, no
  Studio body tab, not persisted.
- [character-document-body-controls.md](character-document-body-controls.md)
  intro: no Player geometry/Studio body tab.
- [player-body-controls.md](player-body-controls.md) old limits: not
  synchronized, no Studio tab, private editor loader.
- [super-persona-adoption.md](super-persona-adoption.md): Editor/Player need
  portable groom playback; Player draws pinned authored groom.
- [research-plan.md](research-plan.md): “8/9 commands, ReplaceLook UI pending”;
  round11 exposed all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/old sclera claims
  superseded. Not current.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
