# Super Persona gap audit

**Snapshot:** 2026-12-21 **06:52 CST**, round-25 status refresh (after round-24
work). This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. The audited G2 result is still
round 23’s FAIL at 2/4 PASS:** G2-1 PASS, G2-4 PASS, G2-2 FAIL, G2-3 FAIL
partial. Round-24 changes advance G2-2 (editable digest, persistent program
redo/undo, two CharacterFacePose commands) but **there is no G2 re-audit** and
the round-23 receipt still records G2-2 FAIL.

Round 24 also wired the **Studio wgpu macro preview** (persisted macro →
MHR static geometry → GLB order → Clay/Skin; 33 super_persona tests) and added
**Hair LOD1 compact tier** (subdiv1; near-lossless half segments/memory;
Studio-only). H06 remains opt-in. ANSUR A3, cloth generality, broad coverage
and release clearance remain open. No G3–G8 receipt; no signed gate or parity
claim.

## Evidence run (reported round 25)

```text
super-persona (round24 core run)     81 passed, 0 failed, 1 ignored
foreplay-editor --lib super_persona  33 passed (same 33 without NPZ env; 3 new tests skip)
G2 round23 audited: program/CLI/probe37, g2 probe10, cross-surface1,
  identity_morph1, Studio super_persona31
foreplay-editor --lib persona        65 passed,7 ignored (last recorded before round24 tests)
foreplay-editor --lib super_persona_session 14 passed (last recorded; plus round24 macro test)
foreplay-harness --lib super_persona  11 passed (last G2 run)
foreplay-persona --lib               257 passed,7 ignored (last recorded; not rerun round24)
foreplay-harness                      96 full / 11 super_persona / 18 tools
foreplay-render --lib persona         35 passed
foreplay-player                      20 passed
hair guard: editor bin12; authored_groom6; authored_grooms4/hairGPU7; Player groom4
```

The one ignored super-persona test is the fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18. Round24 core run adds 3
`program_editable_digest_redo` and 2 `character_document_face_pose` tests.

## 1. Gates and round-24 evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (all four bullets). | Both `signed:false`, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, full `source_assets`/`canonical_units` absent; not legal clearance. |
| **G2 — audited FAIL 2/4 (round23)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json), `90bf5f11…` (3,986 files,10:42:56Z,not frozen). **G2-1 PASS:** lock/CAS/freshness held. **G2-4 PASS re-audited:** EditorCommand::InsertNode pinning doc+revision, execute_command journal, undo/redo,invariants; attach path memory-only/InsertNode only/legacy separate. **G2-2 FAIL:** round23 had13 variants only, no rig/pose/groom/garment/animation/provenance-export, full canonical_digest changed, no program redo/replay. **G2-3 FAIL partial:** six typed variants exist; UnresolvedRefs/UnsupportedCapability command-level; RightsViolation/TopologyMismatch/DeterminismMismatch/JobNotApproved helper-only. | G2-2 round24 progress listed below, **not re-audited**; remaining groom/garment/animation/provenance-export families, CLI/harness coverage of new face-pose commands, fresh audit. G2-3: wire four families through mutating commands with atomic reject→unchanged→reopen. No G2 pass/no G3–G8. |
| **Round-24 G2-2 progress (not a gate re-audit)** | [super-persona-g2-2-round24.md](super-persona-g2-2-round24.md): **editable_digest()** SHA-256 compact project JSON minus top-level revision,parent_revision,edit_log (covers all other fields incl embedded document; canonical_digest unchanged); independent recompute tests. **Program undo/redo:** persistent stacks rebuilt from edit log on open, can_undo/can_redo, undo/redo commit new monotonic revisions with CAS/freshness, redo branch cleared by new command, walks multi-step no toggle; new tests cover reopen/branch/stale. **CharacterFacePose:** Neutral/Blink/Smile/JawOpen, document optional field, Set/ClearCharacterFacePose; maps to existing PersonaFacePose 263 weights; 2 new variants (now 15 in core), not CLI/harness. | **Not re-audited: receipt still G2-2 FAIL.** Missing groom/garment/animation/provenance-export families; new face-pose commands not CLI/harness; pose family is named presets not skeletal; no full pose/transform matrix. Round24 core super-persona run81/1. |
| **Studio wgpu macro preview (round24)** | [mhr-static-macro-preview.md](research/mhr-static-macro-preview.md): persisted 29-control program.humanoit_macro→MhrStaticModel(18,439 LOD1)→GLB-order map19,455 validated vs36,874 official triangles (max rest error8.57e-7m)→PreviewLook Clay/Skin; 768² PNG clay/skin (82,734/82,186px change from default). Studio checkbox/session/example share path. 33 super_persona tests (same count without env;3 new skip). | Rest only, no pose correctives/skinning/animation; independent of body_controls; no macro document agreement line; official NPZ env-local; derived preview only; no LOD/streaming/real-time; GLB order map tied to this starter. |
| **Hair LOD1 compact tier (round24)** | [tina-hair-round24.md](tina-hair-round24.md): `--hair-look subdiv=1` keeps all68,005 curves, packed segments3,047,186,memory292,529,856 exact/402,653,184 cap(−50%),~6.09M tris; spec8.2516→8.2122, a*11.736,chroma20.242,L*22.980,mask35,260(−0.29%),hairline63/97. Hash6283814a…, default d21635aa… unchanged. Curve-budget34k/51k rejected (hairline51–56/97). | Studio-only; Player already1 subdivision unchanged; halves segments/memory not curve vertices; no card bake; one front view; no parity. H06 remains opt-in (round23 decision). |
| **H06/src-tint & Player all3 carry** | H06 normalization r=sat/.28,Studio1/r,Player sqrt(1/r),all6 spec/chroma5/6, masks/hairline unchanged; buns brighten (Studio HighL*+13.7%/Low+6.4%,Player+5.7%/+3.1%), volume cost. | H06 stays opt-in; Studio/Player exponent split; no UE parity; cards/physics/LOD/editor/broad styles. |
| **Cloth round22 carry** | best full synthetic strain.95/1.2+area.25 **35/121 fail**,35 flips,worst.29461mm,ratio.8161–1.3436,dot−.0369,stretch1.1588,790.8s; strain-only33,area-only none; window pass;static t0 clean;defaults unchanged. | Still no pass; no true gait clip; no self-collision/layers/CCD/runtime sim; top material bake/UV. |
| **ANSUR refit / static / face** | ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails; `mhr_static`69/69 rest parity9.537e-7m,.732ms;v16 gates188/36/18.6;v18 iris opt-in. | A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity. |
| **Release** | Round10 licence/allowlist/audit/SBOM; G0/G1 candidates. | Unsigned candidates; G2 fail; no G3–G8; no legal clearance/P0. |

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4; needs re-audit after
   round24.** G2-2 remaining: groom/garment/animation/provenance-export
   families, CLI/harness coverage of face-pose commands, confirmation of
   editable_digest/program redo. G2-3: wire topology/rights/determinism/
   provider-job variants through mutating families and atomic
   reject→unchanged→reopen tests. Then G3–G8.
2. **Cloth generality:** round22 best35/121/35 flips; no adopted solver; no
   true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI+Studio macro preview wired (33 tests), but
   rest only/no pose correctives/no body-controls agreement; ANSUR A3 fails
   despite refit; need pose correctives, landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision stands (buns brighten,cost); LOD1
   compact tier halves segments/memory near-losslessly but is Studio-only and
   does not reduce curve vertices; no cards/physics/groom editor/broad
   styles/UE parity.
5. **Face/eye and coverage:** iris detail opt-in/procedural, no authored maps/
   parity; tone/HF/eyelid geometry; universal runtime, full command families,
   rights ledger, broad body/hair coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Studio doc has an old line saying there is no cross-process file freshness/
  lock check; round22 G2-1 added lock/CAS (revalidated round23).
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
- Round-8 hair placement, 675-overlap strap, round-13 105/121/old sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2](gates/G2-edit-receipt.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [Studio macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md)
- [MHR macro CLI](research/mhr-static-document-cli.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md)
- [Studio round23](studio-super-persona-adoption.md) · [Hair round23](tina-hair-round23.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
