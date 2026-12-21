# Super Persona status

**Snapshot:** 2026-12-21 **06:52 CST**, round-25 status refresh (after round-24
work). [super-persona.md](super-persona.md) is the target specification;
[super-persona-gap-audit.md](super-persona-gap-audit.md) is the gap register.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified. “Verified” is component evidence, not a
signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. The audited G2 result is still
round 23’s FAIL at 2/4 PASS (G2-1 PASS, G2-4 PASS, G2-2 FAIL, G2-3 FAIL
partial).** Round-24 changes advance G2-2 but there is **no G2 re-audit**:
`editable_digest` (content digest excluding revision bookkeeping), persistent
program-level undo/redo rebuilt from the edit log, and two typed
`CharacterFacePose` commands now exist; groom/garment/animation/provenance-
export families, CLI/harness coverage for the new commands, and a fresh audit
remain. The round-23 receipt still records G2-2 FAIL.

Round 24 also wired the **Studio wgpu macro preview** (persisted 29-control
Humanoit macro → MHR static geometry → GLB order → Clay/Skin; 33
`super_persona` tests), and added a **Hair LOD1 compact tier**
(`--hair-look subdiv=1`: half segments/memory, near-lossless; Studio-only).
No G3–G8 receipt; no signed gate, parity, or release-clearance claim.

## Evidence and test counts (reported round 25)

| Check | Result | Scope |
| --- | ---: | --- |
| `super-persona` (round-24 core run) | **81 passed, 0 failed, 1 ignored** | new digest/redo/face-pose tests |
| `foreplay-editor --lib super_persona` | **33 passed** | round-24 macro preview; same 33 without NPZ env (3 tests skip) |
| G2 round-23 verification (audited) | program/CLI/probe **37** (g2 probe10), cross-surface1, identity_morph1; super_persona31 | last gate run before round-24 |
| `foreplay-editor --lib persona` | **65 passed, 7 ignored** | last recorded (before round-24 preview tests) |
| `foreplay-editor --lib super_persona_session` | **14 passed** | last recorded; plus round-24 macro preview test |
| `foreplay-harness --lib super_persona` | **11 passed** | last G2 run |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded; not rerun round 24 |
| `foreplay-harness` | **96 full / 11 `super_persona` / 18 tools** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |
| hair guard | editor bin **12**; authored_groom6; render authored_grooms4/hairGPU7; Player groom4; source_intake10/3 ignored | last recorded |

The one ignored super-persona test is the fixture-gated Humanoit handoff case.
G0 snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18. Round-24 code adds 3
`program_editable_digest_redo` tests and 2 `character_document_face_pose`
tests. No full foreplay-persona all-target rerun is claimed.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, full `source_assets`/`canonical_units` absent.

### G2 — audited FAIL 2/4 (round 23); round-24 G2-2 progress not re-audited

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 23, snapshot `90bf5f11…` (3,986 files,10:42:56Z,not frozen), FAIL,
signedfalse; round21/22 receipts preserved.

- **G2-1 PASS:** file lock/CAS/freshness held; stale Studio apply/save rejected.
- **G2-4 PASS (re-audited):** `EditorCommand::InsertNode` scene placement pins
  `persona_document`+revision; execute_command journal; undo/redo; invariant
  tests; attach path session-memory only, InsertNode only, legacy path separate.
- **G2-2 FAIL (audited, unchanged in receipt):** round-23 had 13 command
  variants only, no rig/pose/groom/garment/animation/provenance-export,
  full canonical_digest changed after undo, no program redo/replay.
  **Round-24 advances (not yet audited):** see below.
- **G2-3 FAIL (partial, unchanged by round24):** six typed variants exist;
  UnresolvedRefs on ReplaceLook and UnsupportedCapability on attach/look have
  command-level paths; RightsViolation, TopologyMismatch, DeterminismMismatch
  and JobNotApproved are helper-only and need mutating command families.
- No G2 candidate pass; no G3–G8 receipt.

### Round-24 G2-2 implementation (not a gate re-audit)

Source: [super-persona-g2-2-round24.md](super-persona-g2-2-round24.md).

- **Editable digest:** `SuperPersonaProgram::editable_digest()` and
  `SuperPersonaProject::editable_digest()` SHA-256 the compact project JSON
  with only top-level `revision`, `parent_revision` and `edit_log` removed.
  It covers every other field (including embedded `character_document` as a
  whole snapshot, with its own revision). `canonical_digest()` is unchanged
  and still includes ledger metadata. Tests compare an independent
  recomputation and covered/uncovered mutations.
- **Program-level undo/redo:** `SuperPersonaProgram` has persistent undo/redo
  stacks (`can_undo`/`can_redo`, `undo(expected_revision)`,
  `redo(expected_revision)`, `SuperPersonaChange::Redo`, `NothingToRedo`);
  open/from_project rebuilds stacks from the append-only edit log. Every
  undo/redo is a new monotonic revision, preserves CAS/freshness checks, a new
  command clears redo, and repeated undo walks backwards (no toggle). Tests
  cover full walk, save/reopen at bottom/top/branches, wrong expected revision
  and stale writer.
- **CharacterFacePose command family:** adds 2 typed command variants (now **15**
  in core; CLI/harness still cover the prior 13): `CharacterFacePose::{Neutral,Blink,
  Smile,JawOpen}` (snake_case), `CharacterDocument.face_pose` optional field,
  `with_revised_face_pose`/`publish_face_pose`, and
  `SetCharacterFacePose`/`ClearCharacterFacePose` commands. The four presets
  map to existing `PersonaFacePose::weights()` (263 raw weights); real weight
  output is tested. No-op set/clear is accepted without document revision
  bump; real change marks `["character"]`. Previous 13 commands remain the
  CLI/harness surface; these two are not exposed there yet.
- **Limits:** named face-pose presets, not skeletal pose or skinned evaluation;
  no CLI/harness for the new commands; no groom/garment/animation/provenance-
  export families; **no fresh G2 audit**. The round-23 receipt still says
  G2-2 FAIL.

## Verified now (round-24 delta)

- **Studio wgpu macro preview wired:** persisted 29-control
  `program.humanoit_macro` → `MhrStaticModel` (18,439 LOD1 verts) → GLB-order
  map 19,455 validated against 36,874 official triangles (max rest error
  8.57e-7 m) → existing `PreviewLook::Clay`/`Skin` wgpu renderer; 768×768 PNG
  clay/skin (82,734/82,186 px differ from default macro). Studio checkbox,
  session API and `super_persona_preview --humanoit-macro` share one path.
  Env-gated local NPZ; derived preview only, no revision/dirty; rest pose only,
  independent of body_controls, no pose correctives, no macro document
  agreement line yet. **33 `super_persona` tests** pass with env; same33 with
  env unset (3 new tests skip).
- **Hair LOD1 compact tier (Studio-only):** `--hair-look subdiv=1` keeps all
  68,005 curves/roots, halves packed segments to 3,047,186 and memory
  292,529,856 B exact / 402,653,184 B cap, ~6.09M triangles; spec
  8.2516→8.2122, a*11.736, chroma20.242, L*22.980, mask35,260 (−0.29 %),
  hairline63/97. Hash6283814a…; default unchanged d21635aa…. Curve-budget
  tiers (34k/51k) rejected (hairline51–56/97, mask−8.7 %). Player unchanged
  (already1 subdivision); no card bake; no parity.
- **H06 stays opt-in:** source-tint normalization passes Studio/Player all
  three styles; still opt-in because buns brighten and volume costs time/RSS
  (explicit round-23 decision, no default change).
- **MHR static evaluator:** 69/69 rest parity, 9.537e-7 m worst, .732 ms median;
  unwired at runtime/no pose correctives. ANSUR A3 still fails (refit improved
  P90/stature but 8-name gate unmeasurable).
- **Cloth:** round22 best full synthetic candidate still FAIL **35/121** (35
  flips); strain-only33; area-only no candidate; defaults unchanged; no true
  gait clip, self-collision/layers/CCD/runtime sim.
- **Face/eye:** v16 gates green; v18 iris detail opt-in; no parity. Release
  records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 is audited FAIL 2/4**; need a new audit
   after round-24 changes. For G2-2: remaining groom/garment/animation/
   provenance-export families, CLI/harness coverage of the new face-pose
   commands, and independent re-audit of editable_digest/redo. For G2-3: wire
   topology/rights/determinism/provider-job variants through mutating families
   for command-level atomic reject→unchanged→reopen. Then G3–G8.
2. **Cloth generality:** round22 best35/121 fail/35 flips; strain-only33;
   no adopted solver; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **ANSUR A3:** refit median2.482/P904.270/statureP90.001 but A3 fails; 8-name
   gate unmeasurable; extra inputs negative. **MHR:** macro CLI + Studio macro
   preview wired; need pose correctives, macro/body-controls agreement,
   Studio real-time/LOD, broader validation.
4. **H06/hair look-dev:** H06 opt-in decision stands (buns brighten, cost);
   Studio1/r vs Player sqrt split; LOD1 compact tier adds near-lossless half
   segment/memory; no card bake/no parity; broader styles/cards/LOD/editor.
5. **Face/eye and coverage:** iris detail opt-in/procedural, no authored maps
   or parity; tone/HF/eyelid geometry; universal runtime, full commands,
   rights ledger, broad body/hair coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Studio doc still has an old line saying there is no cross-process file
  freshness/lock check; round-22 G2-1 added the lock/CAS (revalidated round23).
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
- Round-8 hair placement, 675-overlap strap and round-13 105/121/old sclera
  claims are superseded. Not current.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
