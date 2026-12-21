# Super Persona gap audit

**Snapshot:** 2026-12-21 **07:38 CST**, round-26 status refresh (after the
round-25 G2 re-audit). This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. G2 round-25 re-audit is still FAIL
at 2/4 PASS:** **G2-1 PASS**, **G2-4 PASS**, **G2-2 FAIL but moved**, **G2-3
FAIL partial moved**. Round-24/25 additions are now audited where applicable:
editable digest, persistent program undo/redo and CharacterFacePose make`
several G2-2 subchecks pass; round25 adds the rights-ledger family. **Groom,
garments and animation command families remain missing**, and source/anatomy/
look/provenance remain partial. G2-3 still needs command-level preconditions
for topology/rights/determinism/provider job.

**All four new variants (2 face-pose + 2 rights-ledger) are core-only:** zero
occurrences in CLI, harness/MCP, Studio session or persona_studio; CLI/harness
still expose the original 13. No G2 candidate pass, no G3–G8 receipt, no
signed gate, parity, or release-clearance claim.

## Evidence run (reported round 26)

```text
super-persona --all-targets        83 passed, 0 failed, 1 ignored
foreplay-editor --lib super_persona 33 passed
foreplay-harness --lib super_persona 11 passed
G2 program/CLI/new tests/probe      42 passed
character_document_rights           2 passed
G2 cross-surface probe              1 passed
audit check                         exit 0 up to date
foreplay-editor --lib persona       65 passed,7 ignored (last recorded, round23)
foreplay-editor --lib super_persona_session 14 passed (last recorded, +round24 macro test)
foreplay-persona --lib              257 passed,7 ignored (last recorded; not rerun round25)
foreplay-harness                    96 full / 11 super_persona / 18 tools (last recorded)
foreplay-render --lib persona        35 passed (last recorded)
foreplay-player                      20 passed (last recorded)
```

The one ignored super-persona test is the fixture-gated Humanoit handoff.
G0 snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (all four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, full source_assets/canonical_units absent; no legal clearance. |
| **G2 — audited FAIL 2/4 (round25)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json): snapshot `afc07bc0…` (3,993 files,0 missing,13:35:57Z,not frozen), signedfalse; prior receipts preserved. **G2-1 PASS:** CAS/lock/freshness rechecked; cross-surface stale rejected; one concurrent winner. **G2-4 PASS:** round23 re-audit still valid; EditorCommand::InsertNode placement pin doc+revision, journal/undo/redo/invariants; attach path session-memory,InsertNode only. **G2-2 FAIL but moved:**17 variants; PASS subchecks: save/reopen, undo restores prior editable_digest, redo/undo chain replayable across reopen/branches, preview non-leak. FAIL: **groom, garments, animation absent**; source/anatomy/look/provenance partial (only AttachCharacterDocument, body controls+macro, whole ReplaceLook, rights ledger only). **G2-3 FAIL partial moved:** all6 typed variants; UnresolvedRefs+UnsupportedCapability(command-level), RightsViolation now a state-backed export gate (no export command to reject atomically), TopologyMismatch/DeterminismMismatch/JobNotApproved helper-only. | G2-2: add groom/garment/animation families + complete source/anatomy/look/provenance + expose new variants in CLI/harness/Studio. G2-3: rights rejection via an actual export command; topology/determinism/provider-job owning commands with atomic reject→unchanged→reopen. Then G3–G8; no G2 pass. |
| **Editable digest / program redo / face-pose (round24, now audited)** | `editable_digest()` SHA256 compact JSON minus top-level revision,parent_revision,edit_log; covers all other fields including whole embedded doc; canonical_digest still covers ledger. Program undo/redo stacks persistent/rebuild from edit log; new monotonic revision each; CAS/freshness; new command clears redo; multi-step/branch/reopen/stale tests. CharacterFacePose Neutral/Blink/Smile/JawOpen →263 weights via PersonaFacePose; Set/ClearCharacterFacePose; optional doc field. | FacePose named presets only (not skeletal/skinned); 2 face-pose commands core-only; no CLI/harness/Studio exposure; no fresh proof beyond round25 receipt except audit. |
| **Rights ledger (round25)** | [super-persona-g2-2-round25.md](super-persona-g2-2-round25.md): optional `CharacterDocument.rights_ledger`; RightsLedger::validate (asset-id/key mismatch), with_revised/publish; Set/ClearCharacterRightsLedger; gate_character_redistributable_export → typed RightsViolation for missing doc/ledger/unknown/UserProjectOnly. Unknown licences stored but gate-refused; 2 rights tests pass. | Structural validity only (consent/notice meaning not validated); pure precondition not called automatically by save/CLI/exporter; **no export command** for G2-3 atomic refusal; rights-ledger commands core-only; no CLI/harness/Studio exposure. |
| **Command surface / exposure** | 17 SuperPersonaCommand variants in core (13 prior +2 face-pose +2 rights-ledger). CLI has16 `program-*` subcommands + `evaluate-humanoit-macro`; harness18 tools; both still cover13. Verified zero occurrences of the four new variants in `program_cli.rs`, `super_persona_mcp.rs`, `super_persona_session.rs`, `persona_studio.rs`. | Four new commands core-only; no new CLI/harness/Studio exposure. Need expose for full family coverage; Studio whole-state undo uses 13 commands/history but core supports new; no request-id idempotency from UI. |
| **Studio wgpu macro preview (round24)** | [mhr-static-macro-preview.md](research/mhr-static-macro-preview.md): persisted29-control macro→MhrStaticModel(18,439 LOD1)→GLB-order19,455 validated vs36,874 triangles (8.57e-7m max rest error)→Clay/Skin768²;33 super_persona tests; env NPZ; checkbox/session/example. | Rest-only/no pose correctives/skinning/animation; independent of body_controls; no macro document agreement; env local NPZ; derived preview/no LOD/real-time; map tied to starter. |
| **Hair LOD1 compact tier (round24)** | [tina-hair-round24.md](tina-hair-round24.md): subdiv1 keeps68,005 curves, packed3,047,186,memory292,529,856 exact/cap402,653,184,~6.09M tris; spec8.2516→8.2122,mask−0.29%,hairline63/97; hash6283814a…; default d21635aa…. curve-budget34k/51k rejected. | Studio-only; Player already1; halves segments/memory not curve vertices; no card bake; one view/no parity. H06 stays opt-in (buns brighten/cost). |
| **Cloth / ANSUR / face** | Cloth round22 best35/121 fail/35flips; strain-only33; area-only no candidate; defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity. |
| **Release** | Round10 licence/allowlist/audit/SBOM; G0/G1 candidate receipts. | Unsigned candidates; G2 fail; no G3–G8; no legal clearance/P0. |

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4 after round25 — fix and
   re-audit:** G2-2 add groom/garment/animation families and complete partial
   source/anatomy/look/provenance; expose four new variants in CLI/harness/
   Studio. G2-3 make rights an actual export-command rejection; wire topology/
   determinism/provider-job owning command families with atomic
   reject→unchanged→reopen tests. Then G3–G8.
2. **Cloth generality:** best35/121/35flips; no adopted solver; no true gait
   clip; structural solver/contact work; no self-collision/layers/CCD/runtime
   sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI+Studio macro preview wired; rest-only/no pose
   correctives/no body_controls agreement; ANSUR A3 fails; need correctives,
   landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision stands; LOD1 compact tier halves
   segments/memory Studio-only; no cards/physics/groom editor/broad styles/
   parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full commands, rights ledger,
   broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round25).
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
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round25](gates/G2-edit-receipt.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [CharacterDocument](character-document.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [Studio](studio-super-persona-adoption.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
