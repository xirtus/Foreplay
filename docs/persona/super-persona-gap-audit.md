# Super Persona gap audit

**Snapshot:** 2026-12-21 **09:45 CST**, round-30 status refresh (after
round-28/29 quota-recovery garment work and round-30 exposure update). This is
the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0 and G1 remain candidate PASS, unsigned. The latest G2 audit is the round-27
re-audit: FAIL 2/4 — G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved further, G2-3
FAIL partial moved; no G3 attempt.** No fresh G2 audit exists
for the round-28/29 garment work.

**Round-28/29 recovery adds the garment family:** `CharacterDocument.garments`
plus core `SetCharacterGarment`/`ClearCharacterGarment` → **21 core command
variants**; **2 garment tests**. **The 09:43 current-tree exposure update
wires both commands into CLI/harness/Studio: CLI24 `program-*`, harness26
tools, Studio21/21.** This supersedes the round28 addendum’s core-only note.
Round27’s “garment absent” is now superseded in code pending re-audit.
**Animation is the remaining named G2-2 family**; other families stay partial.
No G3–G8 receipt; no signed gate, parity or release-clearance claim.

## Evidence run (reported round 30)

```text
garment recovery: cargo test --offline --locked -p super-persona --test character_document_garment
  → 2 passed
super-persona --lib                 1 passed (recovery check)
super-persona --test program_cli    8 passed
NO full super-persona all-targets run round28/29
round27 last audit: focused47; Studio super_persona37; harness super_persona15;
  cross-surface1; Studio session17; persona_studio38/3 ignored; persona72/7 ignored
round27 harness: 100 full / 15 super_persona / 24 tools (before garment exposure)
round30 harness: 102 full / 17 super_persona / 26 tools
round25 last full all-targets: 83 passed, 0 failed, 1 ignored
foreplay-persona --lib              257 passed,7 ignored (last recorded)
foreplay-render --lib persona       35 passed (last recorded)
foreplay-player                     20 passed (last recorded)
current exposure (source,09:43): CLI24; harness26 tools; Studio21/21
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86,licence-boundary1,Python rights18. Round27 dependency-audit refresh
failed for an unrelated `foil-core` git-dep metadata issue.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; no legal clearance. |
| **G2 — audited FAIL2/4 (round27), no later audit** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) `/` snapshot `dbcb0875…` (4,013 files,0 missing,14:44:11Z). **G2-1 PASS** CAS/lock; **G2-4 PASS** EditorCommand placement. **G2-2 FAIL moved further:**19 variants; PASS surface exposure(24/22/19), save/reopen, editable_digest undo, redo chain, preview no-leak; FAIL garment + animation absent; partial source/anatomy/look/groom/provenance. **G2-3 FAIL partial:** UnresolvedRefs/UnsupportedCapability command-level; DeterminismMismatch command-level via forged groom source pin; RightsViolation state-backed export gate but no export command; TopologyMismatch/JobNotApproved helper-only. | **Round28 recovery adds garment → pending re-audit; animation is now the only named absent G2-2 family.** Partial families remain. G2-3 needs TopologyMismatch+JobNotApproved command owners and actual export-command RightsViolation; atomic reject→unchanged→reopen. No G2 pass/no G3–G8. |
| **Garment family round28/29 (not audited)** | [super-persona-g2-2-round28.md](super-persona-g2-2-round28.md): optional `CharacterDocument.garments` map of `CharacterGarmentAttachment` (id, portable relative .glb, sha256, bytes). `validated_garment_attachment` <=64MiB, GLB2.0 single embedded buffer/BIN, no external image URIs, non-empty skins, skinned triangle POSITION/JOINTS_0/WEIGHTS_0+indices. `with_revised_garment_attachment`/remove validate id/64-cap, identity nochange, unknown id error, key/id mismatch on read, verify stored bytes. `SetCharacterGarment{garment}`/`ClearCharacterGarment{garment_id}` require document; invalid atomic/request id not consumed; undo/redo/digest/reopen/stale/replay tested. 2 tests passed; lib1; program_cli7. | No full all-targets run. **Receipt attach/validate only** — no skin/simulate/render/Player preview binding. Animation absent. No fresh G2 audit. No command-level exposure in docs at9:42, but source 09:43 now has it (next row). |
| **Round-30 current exposure (source 09:43)** | CLI `program_cli.rs` has garment cases → **24 `program-*`**; harness `super_persona_mcp.rs` has both → **26 tools**; Studio `super_persona_session.rs` + `persona_studio.rs` → **21/21** (session has 21 SuperPersonaCommand refs). Source verified; docs for harness/Studio not yet updated. | Exposure is component evidence, no fresh G2 audit. Round28 addendum's "core-only" and previous 22/24/19 counts are superseded. |
| **Round27 surface/audit counts** | At round27: Studio19/19, harness24 tools, CLI22; focused super-persona47, Studio super_persona37, session17, persona_studio38/3 ignored, persona72/7 ignored, harness super_persona15, cross-surface1. Harness full100/15. | Historical; after garment exposure current sizes above; no full suite count for new exposure. No re-audit. |
| **Editable digest / redo / facepose / rights / groom** | Audited round27: editable_digest excludes revision,parent_revision,edit_log; persistent program undo/redo with CAS/freshness; CharacterFacePose four presets→263 weights; rights ledger validation/publish/set-clear+typed export gate; groom set/clear validated receipt. | Facepose presets not skeletal; rights structural only/no export command; groom attach/clear only, no groom editing; garments not integrated into simulation/render; animation absent. |
| **Studio macro preview / Hair LOD1** | Macro preview wired (29-control→18,439→19,455→Clay/Skin768²;33 tests; env NPZ; rest-only); Hair LOD1 subdiv1:3,047,186 segments,292,529,856 exact bytes,spec8.2516→8.2122,mask−0.29%,hairline63/97;Studio-only. | Macro rest-only/no pose correctives/no body_controls agreement/map tied to starter; Hair LOD1 not curve-vertex reduction,no cards/no parity; H06 opt-in. |
| **Cloth / ANSUR / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Round10 licence/allowlist/audit/SBOM. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G0/G1 unsigned, G2 fail, no G3–G8/legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 audited FAIL2/4; needs re-audit after
   round28/29 garment and round30 exposure.** G2-2 now **animation family is
   the remaining named absent family**; verify garment and complete partial
   source/anatomy/look/groom/provenance. G2-3: command owners for
   TopologyMismatch and JobNotApproved; actual export-command RightsViolation;
   atomic reject→unchanged→reopen. Then G3–G8.
2. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
3. **Garment follow-through:** receipt exists but no skin/simulate/render/Player
   bind; no full all-targets after recovery; no G2 audit. Then MHR/ANSUR body:
   macro preview/CLI wired but rest-only/no correctives; A3 fails.
4. **Hair look-dev:** H06 opt-in; LOD1 compact Studio-only; no cards/physics/
   groom editor/broad styles/parity.
5. **Face/eye and coverage:** iris opt-in/procedural, no authored maps/parity;
   tone/HF/eyelid geometry; universal runtime, full commands, rights ledger,
   broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Round27 G2 receipt still says garment absent (round28 adds it; needs
  re-audit). Round28 recovery doc says garment core-only (source 09:43 now
  exposes CLI24/harness26/Studio21). Harness/Studio docs still show prior
  24/19 coverage.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round27).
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round27](gates/G2-edit-receipt.md)
- [Garment recovery](super-persona-g2-2-round28.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [G2-2 round26](super-persona-g2-2-round26.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
