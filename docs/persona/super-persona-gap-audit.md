# Super Persona gap audit

**Snapshot:** 2026-12-21 **09:59 CST**, round-31 status refresh (after the
round-30 G2 re-audit). This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. Round-30 G2 re-audit is still
FAIL 2/4 — G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved further, G2-3 FAIL
(partial; unchanged from round 27). No signed:false candidate pass issued;
G3 was not attempted.**

**21 command variants are now reachable on all surfaces: Studio 21/21,
harness 26 tools, CLI 24 `program-*`.** The round-28/29 garment family is
validated GLB attachment receipts (2 tests) and is exposed by round-30.
**Animation is the only named G2-2 family still absent**; other families
retain partial depth. G2-3 needs command-level TopologyMismatch and
JobNotApproved owners and an actual export-command RightsViolation refusal.
No G3–G8 receipt; no signed gate, parity, or release-clearance claim.

## Evidence run (reported round 31)

```text
round30 G2: attempted 2026-12-21T15:42:54Z; recorded 15:57:00Z
snapshot 607b762b… (4,057 files/0 missing/722,257,928 B at 15:55:59Z)
HEAD d73c360 + uncommitted round-30 exposure; worktree not frozen
focused super-persona                 50 passed,0 failed (12 binaries)
Studio --lib super_persona            39 passed
harness --lib super_persona           17 passed
cross-surface probe                   1 passed (G2 probe10 tests)
super-persona --test program_cli      8 passed
Studio --lib super_persona_session    18 passed
Studio --lib persona_studio           39 passed,3 ignored
Studio --lib persona                  74 passed,7 ignored
harness                                102 full / 17 super_persona / 26 tools
CLI program-*                          24 (all 21 commands)
Studio command coverage                21/21
garment recovery                       character_document_garment2; --lib1
NO full super-persona all-targets run round30
last full all-targets                  83 passed,0 failed,1 ignored (round25)
foreplay-persona --lib                 257 passed,7 ignored (last recorded)
foreplay-render --lib persona          35 passed (last recorded)
foreplay-player                        20 passed (last recorded)
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86,licence-boundary1,Python rights18. Round30 audit refresh wrote 3
files; `--check` exit0. No source code changed by the audit; prior receipts
preserved. No full all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; no legal clearance. |
| **G2 — FAIL2/4 (round30 re-audit)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) / JSON: snapshot `607b762b…`; **G2-1 PASS** CAS/lock cross-surface; **G2-4 PASS** EditorCommand placement; **G2-2 FAIL but moved further** —21 variants; PASS exposure all21(26/24/21), save/reopen(focused50), editable_digest undo, redo chain, preview no-leak; **animation only named absent family**; **G2-3 FAIL partial unchanged** — UnresolvedRefs/UnsupportedCapability command-level; DeterminismMismatch command-level forged-groom source pin; RightsViolation state-backed export gate, no export command; TopologyMismatch/JobNotApproved helpers only. | G2-2 animation family absent; partial depth source/import,anatomy/identity,look,groom,garment,provenance/export. G2-3 command owners TopologyMismatch+JobNotApproved, actual export-command RightsViolation, atomically-tested reject→unchanged→reopen. No candidate pass; no G3–G8. |
| **Garment family round28/29 (audited round30 as attachment only)** | [super-persona-g2-2-round28.md](super-persona-g2-2-round28.md): CharacterDocument.garments map of CharacterGarmentAttachment (id, portable relative .glb,sha256,bytes). validated_garment_attachment≤64MiB, GLB2.0 single embedded buffer/BIN,no external image URIs,nonempty skins,skinned triangle POSITION/JOINTS_0/WEIGHTS_0+indices; with_revised_garment_attachment/remove validate id,64-cap,identity nochange,unknown-id error,key/id mismatch read; verify bytes/digest. SetCharacterGarment/ClearCharacterGarment require document, invalid atomic request id not consumed, undo/redo/digest/save/reopen/stale/replay tested(2). | Attachment only: no layer order/seams/grading/fit/cloth params/simulation/render/Player binding. This is the updated G2-2 garment family — round27 'garment absent' superseded. |
| **Round30 surface exposure** | current tree: CLI24 program-* (adds garment set/clear), harness26 tools, Studio21/21; round30 G2 PASS subcheck "surface exposure all21". Old round27 sizes19 variants/24/22. | No fresh command family after animation; exposure is not gate completion; Studio UI request-id idempotency absent; no generic export command. |
| **Editable digest / redo / facepose / rights / groom** | Audited round30: editable_digest excludes revision,parent_revision,edit_log; persistent program undo/redo with CAS/freshness; CharacterFacePose four presets→263 weights; rights ledger validation/publish/set-clear+typed export gate; groom validated receipt set/clear. | Facepose named presets not skeletal; rights structural only/no export command; groom attach/clear only, no guide/strand/width/colour/group/LOD/collision/cards; garment partial; animation absent. |
| **Studio macro preview / Hair LOD1** | Macro preview wired (29-control→18,439→19,455→Clay/Skin768²;33 tests;env NPZ;rest-only). Hair LOD1 subdiv1:3,047,186 segments,292,529,856 exact bytes,spec8.2516→8.2122,mask−0.29%,hairline63/97;Studio-only. | Macro rest-only/no pose correctives/no body_controls agreement/map tied to starter; Hair LOD1 no curve-vertex reduction,no cards/no parity; H06 opt-in. |
| **Cloth / ANSUR / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Round10 licence/allowlist/audit/SBOM. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G0/G1 unsigned,G2 fail,no G3–G8/legal clearance. |

**Round-30 G2-2 partial-depth detail:** source/import (only
AttachCharacterDocument; no add source/import-plan override/remove source),
anatomy/identity (measurements/locks/regional sculpt/asymmetry/head-body
blend), look (per-field skin layers, accents, freckles, makeup, eye/teeth,
nails, wetness, texture override), groom (guide/strand/width/colour/group/
LOD/collision/cards), garment (layer order, seams, grading, fit target,
cloth params, sim/render binding), provenance/export (notice/consent, export
policy, generic publish). **Only animation has no command family.**

**G2-3 exact remaining:** command-level owners for **TopologyMismatch** and
**JobNotApproved**; an **export command** that atomically refuses with
RightsViolation; out-of-range stays BodyControlError/Validation. Add reject →
snapshot unchanged → reopen last-good tests per category. This is unchanged
from round27.

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 round30 FAIL2/4; no G3 attempt.** Add the
   **animation family** (only named absent G2-2 family); retain 21-surface
   exposure; deepen source/anatomy/look/groom/garment/provenance partial
   families. G2-3: command owners for TopologyMismatch and JobNotApproved; actual export-command RightsViolation; atomic
   reject→unchanged→reopen. Then re-audit G2; then G3–G8.
2. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **Garment depth:** receipt is attachment-only; no layer order/seams/grading/
   fit/cloth params/simulation/render/Player binding. Garment now inside the
   audit scope as minimal family.
4. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
5. **Hair look-dev / face / coverage:** H06 opt-in; LOD1 Studio-only; no cards/
   physics/groom editor/parity. Iris opt-in/procedural; no authored maps;
   tone/HF/eyelid geometry; universal runtime, full commands, rights ledger,
   broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Round27 G2 receipt says garment absent; round30 re-audit supersedes it.
  Round28 recovery doc still says garment core-only; round30 exposes all21 on
  CLI/harness/Studio (24/26/21).
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round30).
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round30](gates/G2-edit-receipt.md) · [round27 prior](gates/G2-edit-receipt-round27.md)
- [Garment recovery](super-persona-g2-2-round28.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [G2-2 round26](super-persona-g2-2-round26.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
