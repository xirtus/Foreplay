# Super Persona gap audit

**Snapshot:** 2026-12-21 **10:30 CST**, round-32 status refresh (after the
round-31 animation/G2-3 follow-up and the round-32 exposure of all 25 commands).
This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. The latest G2 receipt is still the
round-30 re-audit: FAIL 2/4 — G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved
further, G2-3 FAIL partial unchanged; no G3 attempt and no new receipt.**
Round 31 adds code and tests but has not been re-audited.

**Round 31 takes core to 25 `SuperPersonaCommand` variants:** the audited 21
plus **2 animation** (`SetCharacterAnimationClip`/
`ClearCharacterAnimationClip`) and **2 G2-3 owners** (`SetIdentitySculpt`,
`BeginProviderJobSubmission`). A new `export_character_document(policy)` method
supplies the actual export operation for RightsViolation. **Round-32 exposure
landed (source 10:28–10:29): CLI 28 `program-*`, harness 30 tools, Studio
25/25 cover all25 commands.** The export operation remains method-only.
No post-exposure test count is recorded yet.
No G3–G8 receipt; no signed gate, parity, or release-clearance claim.

## Evidence run (reported round 32)

```text
round31 focused super-persona          55 passed,0 failed (13 binaries)
  includes g2_edit_probe 12, character_document_rights 3,
  character_document_animation 2
round31 Studio --lib super_persona     39 passed
round31 harness --lib super_persona    17 passed
round31 cargo check editor+harness     exit0
round31 core command count             25 (21 + 2 animation + 2 G2-3 owners)
round30 G2: attempted 2026-12-21T15:42:54Z; recorded 15:57:00Z
snapshot 607b762b… (4,057 files/0 missing/722,257,928 B at 15:55:59Z)
HEAD d73c360 + uncommitted round-30 exposure; worktree not frozen
round30 focused super-persona          50 passed (12 binaries)
round30 Studio --lib super_persona     39 passed
round30 harness --lib super_persona    17 passed
round30 cross-surface probe             1 passed
round30 Studio session18; persona_studio39/3 ignored; persona74/7 ignored
round30 harness                         102 full / 17 super_persona / 26 tools
round32 harness                         105 full (1 ignored) / 20 super_persona / 30 tools
round32 CLI program_cli                 9 passed
round30 exposure                        CLI24; harness26 tools; Studio21/21
round32 exposure (source10:28-10:29)   CLI28; harness30 tools; Studio25/25 all25
  export_character_document             method only; no transport reference
garment recovery                        garment2; --lib1
NO full super-persona all-targets run round30 or 31
last full all-targets                   83 passed,0 failed,1 ignored (round25)
foreplay-persona --lib                  257 passed,7 ignored (last recorded)
foreplay-render --lib persona           35 passed (last recorded)
foreplay-player                         20 passed (last recorded)
```

The one ignored super-persona test is the fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18. Round30 audit refresh wrote3
files, `--check` exit0; no source code changed by audit. No full all-targets.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; no legal clearance. |
| **G2 — latest FAIL2/4 (round30 re-audit)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) / JSON: snapshot `607b762b…`; **G2-1 PASS** CAS/lock cross-surface; **G2-4 PASS** EditorCommand placement; **G2-2 FAIL but moved further** —21 variants; PASS exposure all21(26/24/21), save/reopen(focused50), editable_digest undo, redo chain, preview no-leak; **animation absent**; partial families; **G2-3 FAIL partial unchanged** — UnresolvedRefs/UnsupportedCapability command-level; DeterminismMismatch command-level forged-groom source pin; RightsViolation state-backed export gate, no export command; TopologyMismatch/JobNotApproved helpers. | Round31 adds animation + G2-3 owners/export method but **not audited**. Need independent re-audit; complete partial source/anatomy/look/groom/garment/provenance; more complete export policy/notice/consent/generic publish. No candidate pass; no G3–G8. |
| **Animation clip family round31 (component, not audited)** | [super-persona-g2-2-round31.md](super-persona-g2-2-round31.md): optional CharacterDocument.animations map keyed by exact glTF animation name; CharacterAnimationClip pins clip_name,source_sha256/source_bytes,clip_sha256(compact animation JSON),channels,samplers. validated_animation_clip rereads source GLB,verifies exact bytes/hash,exactly one named animation,channel/sampler/accessor structure+interpolation; verify re-derives; with_revised_animation_clip/remove + Set/ClearCharacterAnimationClip; attached doc required; invalid/source-forged atomic reject; unknown clear error; identity no-change; 64-cap; digest/undo/redo/stale/replay/save-reopen. 2 tests. | **Validated reference only**: no retarget map,face curves,keyframe evaluation/playback,clip editing; source change invalidates receipts; channel/sampler metadata pinned but keyframe values transitively via source hash. Not yet exposed. |
| **G2-3 owners + export round31 (component, not audited)** | `SetIdentitySculpt{sculpt}` owns TopologyMismatch via validate_identity_sculpt_topology (mismatched triangles rejected atomically, same request id then succeeds, undo); `BeginProviderJobSubmission{ledger,job_id,exact_request}` owns JobNotApproved via require_provider_job_approved+begin_submission (Draft rejected atomically; approved→Submitting; undo); new state fields identity_sculpt/provider_job_ledger in project/session editable state. `export_character_document(policy) -> SuperPersonaExportReceipt{revision,canonical_digest,asset_ids}`: success returns cleared asset list without state mutation, unknown licence typed RightsViolation with snapshot unchanged. | Latest G2 receipt (round30) still records old helper-only/export-gate state; round31 changes need re-audit. Confirm atomic reject→unchanged→reopen semantics per new owner; no generic export policy/notice/consent pipeline claimed. No exposure. |
| **Round-32 exposure (source10:28–10:29)** | Current tree: **CLI28 `program-*`, harness30 tools, Studio25/25**, all25 commands. Round30 exposure was CLI24/harness26/Studio21 for the audited21. Round32 exposes animation set/clear, identity sculpt, provider-job submission; `export_character_document` remains method-only (no transport ref found). | Post-exposure checks: harness super_persona20, full harness105 passed/1 ignored, CLI program_cli9 passed; new exposure not audited. Export transport absent. Studio session/state full-state undo covers identity_sculpt/provider_job_ledger. |
| **Garment family round28/29 (audited round30)** | CharacterDocument.garments map of CharacterGarmentAttachment (id,portable relative .glb,sha256,bytes); validated ≤64MiB,GLB2.0 single buffer/BIN,no external image URIs,nonempty skins,skinned triangle attributes; validate id/64-cap/identity no-change/unknown id error/key-id mismatch on read; verify bytes/digest; Set/ClearCharacterGarment atomic, digest/undo/redo/reopen;2 tests. | Attachment only: no layer order/seams/grading/fit/cloth params/simulation/render/Player binding. |
| **Editable digest / redo / facepose / rights / groom** | Round30 audited: digest excludes revision,parent_revision,edit_log; persistent program undo/redo CAS/freshness; facepose 4 presets→263 weights; rights ledger validation/publish/set-clear + typed gate (now new export method round31); groom validated receipt set/clear. | Facepose named presets not skeletal; rights structural/no full policy; groom attach/clear only,no guide/strand/width/colour/group/LOD/collision/cards; garment partial; deeper families remain. |
| **Studio macro preview / Hair LOD1** | Macro preview wired (29-control→18,439→19,455→Clay/Skin768²;33 tests;env NPZ;rest-only). Hair LOD1 subdiv1:3,047,186 segments,292,529,856 exact bytes,spec8.2516→8.2122,mask−0.29%,hairline63/97;Studio-only. | Macro rest-only/no pose correctives/no body_controls agreement/map tied to starter; Hair LOD1 no curve-vertex reduction,no cards/no parity; H06 opt-in. |
| **Cloth / ANSUR / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Round10 licence/allowlist/audit/SBOM. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G0/G1 unsigned,G2 fail,no G3–G8/legal clearance. |

**G2-2 partial depth after animation:** all seven §4.3 families now have at
least a minimal command; deeper partial families remain: source/import (only
AttachCharacterDocument; no add source/import-plan override/remove source),
anatomy/identity (measurements/locks/regional sculpt/asymmetry/head-body
blend), look (per-field skin layers,accents,freckles,makeup,eye/teeth,nails,
wetness,texture override), groom (guide/strand/width/colour/group/LOD/
collision/cards), garment (layer order,seams,grading,fit target,cloth params,
sim/render binding), provenance/export (notice/consent,export policy,generic
publish). Animation itself is a validated source-clip receipt attach/clear.

**G2-3 code state after round31:** TopologyMismatch → SetIdentitySculpt,
JobNotApproved → BeginProviderJobSubmission, RightsViolation → new
export_character_document. Prior round30 receipt still calls these helper-only/
state-gate only; they require re-audit. Exact audit-era remaining text is
preserved in the receipt.

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 latest round30 FAIL2/4; round31 code not
   audited.** Re-audit the round31 animation and G2-3 owner changes; verify
   atomic rejects, unchanged snapshot and reopen; deepen partial source/
   anatomy/look/groom/garment/provenance; broader export policy/notice/consent/
   generic publish. Then G3–G8.
2. **Round-32 exposure landed** (CLI28, harness30 tools, Studio25/25 cover
   all25). Validate with recorded tests/re-audit (no post-exposure count yet);
   `export_character_document` remains method-only — expose if contract
   requires a transport.
3. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
4. **Garment depth:** attachment-only receipt; no layer order/seams/grading/
   fit/cloth params/simulation/render/Player binding.
5. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
6. **Hair look-dev / face / coverage; release:** H06 opt-in; LOD1 Studio-only;
   no cards/physics/groom editor/parity. Iris opt-in/procedural, no authored
   maps; tone/HF/eyelid geometry; universal runtime, full commands, rights
   ledger, broad coverage. No G3–G8 receipt/legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Round30 G2 receipt says animation family and G2-3 owners absent; round31
  adds them pending re-audit. Round30 status counts say 21 core; current
  source is 25 (exposure still 21 until updated).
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
- [Animation round31](super-persona-g2-2-round31.md) · [Garment round28](super-persona-g2-2-round28.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Round31 G2-3 follow-up log](gates/logs/G2-r31-precondition-followup.txt)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [G2-2 round26](super-persona-g2-2-round26.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
