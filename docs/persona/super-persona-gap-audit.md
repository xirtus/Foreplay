# Super Persona gap audit

**Snapshot:** 2026-12-21 **08:21 CST**, round-27 status refresh (after round-26
groom family and round-27 CLI/harness exposure). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. Audited G2 is still round 25’s
FAIL at 2/4 PASS:** G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved, G2-3 FAIL
partial moved. No G2 re-audit has happened after the round-26/27 additions.

Round 26 adds the **two-command groom family** → **19 SuperPersonaCommand
variants in core**. Studio exposes **17 of 19** (four face-pose/rights-ledger
commands added; the two groom commands are not in Studio). At round26 harness
had22 tools/17of19; **round27 closes both other surfaces:** harness **24 tools**
covering all19, CLI **22 `program-*` subcommands** covering all19. These are
component changes, not a new gate receipt. No G3–G8 receipt; no signed gate,
parity, or release-clearance claim.

## Evidence run (reported round 27)

```text
super-persona last full recorded      83 passed,0 failed,1 ignored (round25)
  round26 adds 2 character_document_groom tests (no updated full total recorded)
Studio round26: --lib super_persona_session 16 passed;
  persona_studio 37 passed,3 ignored; --lib persona 70 passed,7 ignored
harness tests (round27)                100 full / 15 super_persona
harness tools (round27)               24 (all 19 commands)
CLI program-* subcommands (round27)   22 (all 19 commands)
Studio coverage (round26)             17 of 19 (groom commands unexposed)
G2 round25 verification               42 program/CLI/new tests/probe; rights2;
  cross-surface1; audit exit0; super_persona --lib super_persona 33
foreplay-persona --lib                257 passed,7 ignored (last recorded)
foreplay-render --lib persona         35 passed (last recorded)
foreplay-player                       20 passed (last recorded)
```

The one ignored super-persona test is the fixture-gated Humanoit handoff.
G0 snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86,licence-boundary1,Python rights18. Studio did not complete a full
super-persona run in round26; the last recorded full run was 83/1.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…`. | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, full source_assets/canonical_units absent; not legal clearance. |
| **G2 — audited FAIL 2/4 (round25), no later audit** | [G2-edit-receipt.md](gates/G2-edit-receipt.md), snapshot `afc07bc0…` (3,993 files,0 missing,13:35:57Z,not frozen): FAIL signedfalse. **G2-1 PASS** CAS/lock/freshness; **G2-4 PASS** EditorCommand placement re-audit; **G2-2 FAIL but moved** —17 variants at audit, 13→17 with facepose/rights; save/reopen, editable_digest undo, redo chain, preview non-leak pass; **groom, garments, animation absent at that audit**, source/anatomy/look/provenance partial; **G2-3 FAIL partial moved** — six typed variants; UnresolvedRefs/UnsupportedCapability command-level, RightsViolation state-backed export gate (no export command), topology/determinism/job helpers only. | **Round26 adds groom so that absence is superseded pending re-audit**; garments/animation still absent; partial families source/anatomy/look/provenance. No fresh G2 audit. G2-3 needs actual export command and owning families with atomic reject→unchanged→reopen. Then G3–G8. |
| **Authored-groom family (round26, not audited)** | [super-persona-g2-2-round26.md](super-persona-g2-2-round26.md): `CharacterGroomReceipt` public; optional source SHA256/bytes pins; `validated_authored_groom` checks sidecar bounds/folder/source hash, decodes PGBIND01/PGDRAW01; `authored_groom()` getter, `with_revised_authored_groom(Option<...>)`; `SetCharacterAuthoredGroom`/`ClearCharacterAuthoredGroom`. Tests: forged source → typed DeterminismMismatch; malformed→Validation; atomic; digest/undo/redo/replay/stale/save/reopen; 2 tests. | Embedded snapshot only; no standalone publish/sidecar copy; no per-revision groom history copy; no groom editing; no garment/animation families; core command addition not yet audited. |
| **Command exposure (round26→27)** | Core **19 variants** (13 +2 facepose +2 rights +2 groom). Round26: harness22 tools/17 of19, Studio17/19, CLI16/13. **Round27:** harness **24 tools all19**, CLI **22 `program-*` all19**; source verified new cases/commands. Studio remains **17/19** (facepose/rights UI only; groom not). | All six new character commands now CLI/harness-exposed (round27). Studio still lacks2 groom commands. No G2 audit of new coverage. UI request-id idempotency absent; no export command for rights gate. |
| **Editable digest / program redo / face-pose / rights ledger** | Round24/25 features covered by round25 audit. editable_digest excludes only top-level revision,parent_revision,edit_log; program undo/redo persistent from edit log, CAS/freshness, new command clears redo; CharacterFacePose four presets→263 weights; document rights_ledger validation/publish/set-clear + typed export gate; 2 rights tests. | facepose is named presets not skeletal; rights structural only (consent/notice meanings not validated); pure precondition not automatically called by save/CLI/exporters; no full export policy. |
| **Studio wgpu macro preview / Hair LOD1** | Round24: persisted29-control macro→MhrStaticModel18,439→GLB-order19,455 validated vs36,874 triangles (8.57e-7m rest error)→Clay/Skin768²;33 super_persona tests; env NPZ; rest-only. Hair LOD1 `subdiv=1`:68,005 curves,3,047,186 segments,292,529,856 exact/cap402,653,184,~6.09M tris,spec8.2516→8.2122,mask−0.29%,hairline63/97; Studio-only. | Macro preview rest-only/no pose correctives/skinning/animation, independent of body_controls, no macro doc agreement, map tied to starter; Hair LOD1 not curve-vertex reduction, no card bake/parity, Player unchanged; H06 opt-in. |
| **Cloth / ANSUR / face** | Cloth round22 best35/121 fail/35flips; strain-only33; area-only no candidate; defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,.732ms, unwired. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity. |
| **Release** | Round10 licence/allowlist/audit/SBOM; G0/G1 candidate receipts. | Unsigned candidates; G2 fail; no G3–G8; no legal clearance/P0. |

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL 2/4; needs re-audit after
   round26/27.** G2-2: add **garments, animation**; complete partial
   source/anatomy/look/provenance; groom is a minimal validated attach/clear
   slice, include it in the re-audit. G2-3: command-level RightsViolation via
   actual export command; wire topology/determinism/provider-job through
   owning command families with atomic reject→unchanged→reopen tests.
   Then G3–G8.
2. **Cloth generality:** best35/121/35flips; no adopted solver; no true gait
   clip; structural solver/contact work; no self-collision/layers/CCD/runtime
   sim; top material bake/UV.
3. **MHR/ANSUR body:** macro CLI+Studio macro preview wired; rest-only/no pose
   correctives/no body_controls agreement; ANSUR A3 fails; need correctives,
   landmark operators/wider data.
4. **Hair look-dev:** H06 opt-in decision stands; LOD1 compact tier
   Studio-only; no cards/physics/groom editor/broad styles/parity.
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
- [Groom round26](super-persona-g2-2-round26.md) · [CharacterDocument](character-document.md) · [Harness round27](harness-super-persona.md) · [Studio round26](studio-super-persona-adoption.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
