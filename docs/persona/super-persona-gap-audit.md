# Super Persona gap audit

**Snapshot:** 2026-12-21 **10:54 CST**, round-33 status refresh (after the
round-32 G2 candidate PASS; a G3 attempt is now in progress). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1 and G2 are candidate PASS, unsigned. G2 round-32 re-audit: PASS
4/4 bullets, signed:false, snapshot `232bcd89…`; owner signature is still
required. This is a candidate PASS, not a signed gate.**

**G3 attempt in progress (actual execution log present):**
`gates/logs/G3-r33-foreplay-persona-dna-v28-lib-20261221T1651Z.log` records
RUN G3-r33, START 2026-12-21T16:52:02Z, CMD `cargo test --locked -q -p
foreplay-persona --lib dna_v28`. No result is recorded yet and no G3 receipt
exists at this snapshot. No G3 pass is claimed. No G3–G8 receipt; no signed
gate, parity, or release-clearance claim.

**25 `SuperPersonaCommand` variants are covered on all surfaces: CLI 28
`program-*`, harness 30 tools, Studio 25/25.** Round31 added animation plus
the G2-3 owners and actual export operation; round32 closed exposure. The G2
PASS is at the gate's explicit minimal-example standard. Deeper features
remain partial (listed below); that is scope beyond the gate, not a gate
failure.

## Evidence run (reported round 33)

```text
round32 G2: attempted 2026-12-21T16:22:48Z; recorded 16:43:00Z
snapshot 232bcd89… at16:41:55Z (4,187 files/0 missing/765,037,310 B)
HEAD 50b75ce + uncommitted round-32 exposure; worktree not frozen
exposure edits last16:36:13Z; no G2 source change after
RESULT: G2 PASS (candidate), signed:false — all four bullets pass
focused super-persona                 56 passed,0 failed (13 binaries)
Studio --lib super_persona            41 passed
harness --lib super_persona           20 passed
cross-surface probe                   1 passed (G2 probe12)
harness                               105 full (1 ignored)/20 super_persona/30 tools
CLI program_cli                       9 passed
audit refresh                         3 files written; --check exit0
exposure                              CLI28; harness30 tools; Studio25/25
command count                         25
previous round31                       focused55; Studio39; harness17; check exit0
garment recovery                      garment2; --lib1
NO full super-persona all-targets run round32
last full all-targets                 83 passed,0 failed,1 ignored (round25)
foreplay-persona --lib                257 passed,7 ignored (last recorded)
foreplay-render --lib persona         35 passed (last recorded)
foreplay-player                       20 passed (last recorded)
```

The one ignored super-persona test is the fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18. Round32 audit refresh wrote3
files, `--check` exit0. No source code changed by the audit. No full
all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | [G0](gates/G0-baseline-receipt.md) on `17eeb21f…`; [G1](gates/G1-import-receipt.md) on `803d2ed1…` (all four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; owner signatures; no legal clearance. |
| **G2 — candidate PASS 4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md) / JSON: snapshot `232bcd89…` (4,187 files/0 missing/765,037,310 B at16:41:55Z), attempted16:22:48Z/recorded16:43:00Z; HEAD50b75ce + uncommitted round32 exposure; worktree not frozen. **G2-1 PASS** cross-surface CAS/lock (G2 probe12). **G2-2 PASS** minimal-example standard: all eight §4.3 families have ≥1 example; focused56, Studio41, harness20; save/reopen, editable_digest undo, redo replay, preview no-leak. **G2-3 PASS** all six typed variants owned (below). **G2-4 PASS** placement, Studio41. | Owner signature required; not a signed gate. Scope note (not failure): deeper partial families below. Previous round30 receipt archived; previous receipt is not current. **G3 attempt in progress: actual log only, no result/receipt yet.** |
| **Round31 animation family (included in G2 PASS)** | [super-persona-g2-2-round31.md](super-persona-g2-2-round31.md): optional CharacterDocument.animations map keyed by exact glTF animation name; CharacterAnimationClip pins clip_name,source_sha256/source_bytes,clip_sha256(compact animation JSON),channels,samplers; validated_animation_clip rereads source GLB, verifies bytes/hash, one named animation, channel/sampler/accessor structure+interpolation; verify re-derives; with_revised_animation_clip/remove + Set/ClearCharacterAnimationClip; attached doc; invalid/source-forged atomic reject; unknown clear error; identity no-change;64-cap;digest/undo/redo/stale/replay/save-reopen;2 tests. | Validated reference only: no retarget map, face curves, keyframe evaluation/playback, clip editing; source change invalidates receipts. Included in G2-2 PASS, but deeper animation remains partial. |
| **G2-3 typed variants — PASS (round32)** | **UnresolvedRefs**: ReplaceLook (atomic reject/valid commit). **UnsupportedCapability**: AttachCharacterDocument source scope + look capability helper. **DeterminismMismatch**: SetCharacterAuthoredGroom forged source pin. **TopologyMismatch**: SetIdentitySculpt via validate_identity_sculpt_topology (mismatched triangles atomic; same request id then succeeds; undo). **JobNotApproved**: BeginProviderJobSubmission via require_provider_job_approved+begin_submission (Draft atomic; approved→Submitting; undo). **RightsViolation**: export_character_document(policy) → SuperPersonaExportReceipt{revision,canonical_digest,asset_ids}; missing doc/ledger/unknown licence/non-redistributable typed, snapshot unchanged/no payload; cleared→receipt. Out-of-range body controls remain atomic Validation, no distinct OutOfRange variant. RightsViolation is a pure export operation, not a SuperPersonaCommand; no CLI/harness/Studio transport reference for export. | G2-3 PASS at these typed owners. Broader export policy/notice/consent/generic publish remains out of scope and partial; export transport absent. |
| **Round32 exposure** | **CLI28 `program-*`, harness30 tools, Studio25/25** cover all25 commands; round30 was 24/26/21 for the audited21. Newly exposed animation set/clear, identity sculpt, provider-job submission. | All25 exposed; deeper API surface for export method not transported. No post-audit changes assumed. |
| **Garment family (round28/29; in G2-2 PASS)** | CharacterDocument.garments map of CharacterGarmentAttachment (id,portable relative .glb,sha256,bytes); validated≤64MiB,GLB2.0 single embedded buffer/BIN,no external image URIs,nonempty skins,skinned triangle POSITION/JOINTS_0/WEIGHTS_0+indices; id/64-cap/identity no-change/unknown id error/key-id mismatch on read; verify bytes/digest; Set/ClearCharacterGarment atomic; digest/undo/redo/reopen;2 tests. | Attachment only: no layer order/seams/grading/fit/cloth params/simulation/render/Player binding. |
| **Editable digest / redo / facepose / rights / groom** | Included in G2 PASS: editable_digest excludes revision,parent_revision,edit_log; persistent program undo/redo CAS/freshness; facepose4 presets→263 weights; rights ledger validation/publish/set-clear + export operation; groom validated receipt set/clear. | Named presets only (not skeletal); rights structural/no complete policy; groom attach/clear only; deeper partial features remain. |
| **Studio macro preview / Hair LOD1** | Macro preview (29-control→18,439→19,455→Clay/Skin768²;33 tests;env NPZ;rest-only). Hair LOD1 subdiv1:3,047,186 segments,292,529,856 exact bytes,spec8.2516→8.2122,mask−0.29%,hairline63/97;Studio-only. | Macro rest-only/no pose correctives/no body_controls agreement/map tied to starter; Hair LOD1 no curve-vertex reduction,no cards/no parity; H06 opt-in. |
| **Cloth / ANSUR / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Round10 licence/allowlist/audit/SBOM. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G3 attempt in progress (log only; no result/receipt); G4–G8 not attempted/no receipt; no legal clearance. |

**G2 minimal-example families (all PASS):** source/import
AttachCharacterDocument; anatomy/identity SetBodyControls, SetIdentitySculpt,
SetHumanoitMacro; rig/pose Set/ClearCharacterFacePose; look ReplaceLook;
groom Set/ClearCharacterAuthoredGroom; garments Set/ClearCharacterGarment;
animation Set/ClearCharacterAnimationClip; provenance/export
Set/ClearCharacterRightsLedger + export operation.

**Deeper features beyond the gate's minimal standard (partial, not a gate
failure):** source/import plans; anatomy measurements/locks/regional sculpt/
asymmetry/blend; look layers; groom editing; garment layer/seams/grading/fit/
cloth simulation; animation retarget/face curves/playback; provenance
notice/export policy/generic publish.

## 2. Top remaining gates / latest priorities

1. **G0/G1/G2 candidate PASS all await owner signatures.** G2 is PASS 4/4 as
   candidate, signed:false. **G3 attempt in progress:** actual
   `gates/logs/G3-r33-foreplay-persona-dna-v28-lib-20261221T1651Z.log` exists
   (START16:52:02Z, `cargo test ... --lib dna_v28`), no result or receipt yet.
   No G3–G8 receipt, parity or legal clearance claim.
2. **Deeper capability work beyond G2's minimal standard:** complete
   source/import plans; anatomy measurements/locks/regional sculpt/asymmetry/
   blend; look layers; groom editing; garment layer/seams/grading/fit/cloth
   simulation; animation retarget/face curves/playback; provenance notice/
   export policy/generic publish.
3. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
4. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
5. **Hair/face/coverage:** H06 opt-in; LOD1 Studio-only; no cards/physics/
   groom editor/parity. Iris opt-in/procedural; no authored maps; tone/HF/
   eyelid geometry; universal runtime, full commands, rights ledger, broad
   coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Round30 G2 material and round27/25 receipts are archived; the round32
  candidate PASS supersedes the earlier assessment. Round32 exposure
  (CLI28/harness30/Studio25) supersedes round30's 24/26/21.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [round30 prior](gates/G2-edit-receipt-round30.md)
- [Animation round31](super-persona-g2-2-round31.md) · [Round31 G2-3 follow-up log](gates/logs/G2-r31-precondition-followup.txt)
- [Garment round28](super-persona-g2-2-round28.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [G2-2 round24](super-persona-g2-2-round24.md) · [G2-2 round25](super-persona-g2-2-round25.md) · [G2-2 round26](super-persona-g2-2-round26.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
