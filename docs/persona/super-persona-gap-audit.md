# Super Persona gap audit

**Snapshot:** 2026-12-21 **14:25 CST**, round-36 status refresh (after the
round-35 G3 candidate PASS). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned. G3 round-35 re-audit: PASS
4/4 bullets, signed:false, snapshot `0b386904…`; owner signature required.**
**G4 is in progress** (lead-reported; no G4 receipt or gate-log artifact
appears in `docs/persona/gates` at this snapshot). No G5–G8 receipt; no signed
gate, parity or release-clearance claim.

**G3 round35 closes the round34 G3-3 default-runtime gap:** round35 adds
default v2.8 Player consumption via `cook_persona_pack_from_dna` auto-routing,
FPPERS01 v3 optional `dna_v28`, `from_pack`→`try_from_pack` auto-attach, and
`update_resident` using `DnaV28Rig::evaluate_for_tier` for DNA packs.
Round35 also added the opt-in Studio DNA2.8 preview checkbox. **No-DNA packs
still keep the labelled legacy263→808 fallback** (synthetic/most current packs
have dna_v28=None until cooked from v2.8 or with_dna_v28).

**25 `SuperPersonaCommand` variants remain covered on all surfaces: CLI 28
`program-*`, harness 30 tools, Studio 25/25.** G2 remains candidate PASS4/4,
signed:false.

## Evidence run (reported round 36)

```text
round35 G3: attempted 2026-12-21T19:21:15Z; recorded 20:19:00Z
snapshot 0b386904… at20:15:59Z (4,621 files/0 missing/805,649,787 B)
HEAD 4ebd99e8… (clean tree at commit); not frozen
RESULT: G3 PASS (candidate), signed:false — G3-1,G3-2,G3-3,G3-4 all PASS
Player --lib persona_runtime       9 passed,0 failed
assets --lib persona_pack          5 passed,0 failed
Studio --lib dna_v28_preview       5 passed,0 failed (4 module+1 checkbox)
new test cooked_v28_pack_auto_attaches_dna_default_and_survives_restart
previous round34: G3 FAIL3/4 snapshot5cf1dc58…; prior receipts archived
no full all-targets run round35
G2 round32 candidate PASS4/4 signed:false; snapshot232bcd89…; focused56,Studio41,harness20
exposure CLI28/harness30 tools/Studio25;25 command variants
last full super-persona all-targets83 passed/1 ignored (round25)
G4 in progress (lead-reported; no G4 receipt/log artifact at snapshot)
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7(library252/7), super62/1,assets86,
licence-boundary1,Python rights18. No full all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | G0 `17eeb21f…`; G1 `803d2ed1…` (four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; owner signatures; no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`; G2-1,G2-2(minimal-example standard),G2-3,G2-4 PASS;25 variants all surfaces CLI28/harness30/Studio25; focused56,Studio41,harness20; audit refresh3 files,--check0. | Owner signature required; candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — candidate PASS4/4, signed:false (round35)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md)/JSON: attempted19:21:15Z, recorded20:19:00Z; snapshot `0b386904…` at20:15:59Z (4,621 files/0 missing/805,649,787 B); HEAD4ebd99e8… clean at commit; not frozen. G3-1,G3-2,G3-3,G3-4 PASS. Previous [round34](gates/G3-rig-receipt-round34.md) archived. | Owner signature required; candidate only. Residual labelled legacy fallback for no-DNA packs (below). **G4 in progress** (no G4 receipt/log artifact yet). |
| **G3-1 PASS** | Face LOD0 33,845 vertices/9 meshes: direct OpenRigLogic oracle neutral/blink/jaw-open4.76837158203125e-7m, smile5.9604644775390625e-7m. Body LOD0: direct oracle on `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` gives30,455 vertices/91,365 floats, max abs4.76837158203125e-7m,42,884 differing floats, tolerance≤1.0e-6m; oracle face presets give same body input → one neutral body full-mesh case. Body evaluator stats3,078 joints,nonzero1232,named29/39,RBF prefix<5e-5. | Recorded **non-envelope caveat:** deterministic raw body gives joint max0.013106346130371094, skinned max0.09169268608093262m vs oracle (upstream RBF FMA contraction; documented3.05e-5 joint with upstream RBF). Not claimed face-envelope parity. Evidence [G3-r34-body-oracle-compare.txt](gates/logs/G3-r34-body-oracle-compare.txt). |
| **G3-2 PASS** | Direct `DnaV28Character::evaluate/skin` equals direct evaluator/skin; dirty ECS equals direct; clean sentinel untouched; out-of-range tier keeps old output and dirty flag. 36 dna_v28 library tests (round34 unchanged). | Preserve. |
| **G3-3 PASS** | Main Player production consumer: `cook_persona_pack_from_dna` auto-routes v2.8 DNA to `cook_persona_pack_from_dna_v28`; FPPERS01 v3 optional dna_v28 (64MiB cap, v2 back-read); `from_pack`→`try_from_pack` auto-attaches DnaV28Rig; `update_resident` uses DnaV28Rig::evaluate_for_tier for Some(rig), legacy only no-DNA; invalid embedded DNA Err (no silent fallback). Studio: dna_v28_preview module + opt-in checkbox (default false). Six Euler orders/blend-shape copy PASS; ML explicit limit, refs ml_controls0. New test cooked_v28_pack_auto_attaches_dna_default_and_survives_restart (cook→autoattach→update equals rig→FPPERSv3 reopen→corrupt DNA Err not fallback). Player persona_runtime9 passed; assets persona_pack5; Studio preview5. | **Residual scope:** legacy263→808 fallback remains for no-DNA packs (labelled); synthetic/most current packs have dna_v28=None until cooked from v2.8 or with_dna_v28 — labelled fallback, not a v2.8 path. Not a gate gap. |
| **G3-4 PASS** | MHR starter round33 unchanged: neutral1.091e-6m,pose4.773e-6m,three morphs;18,439→19,455 verts/36,874 tris/126 joints; raw+receipt SHA and reopened position/index digests identical; pose_correctives=false. Legacy rig_eval6 tests pass separately. | Preserve. |
| **G4 — in progress** | Lead-reported in-progress at snapshot; **no G4 receipt or gate-log artifact in docs/persona/gates**. | No G4 claim or receipt. Look/material compiler gate is next; proceed only on its own evidence. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4 (round32); all25 exposed; 25 command variants. | Partial: source/import plans; anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers; groom editing; garment layer/seams/grading/fit/cloth params/simulation/render binding; animation retarget/face curves/keyframe playback; notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Hair LOD1 Studio-only; H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G5–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G4 in progress** (lead-reported): the look/material compiler gate is
   next. No G4 receipt or gate-log artifact is present yet. Proceed only on
   its own evidence; G0–G3 candidate PASS await owner signatures.
2. **G3 residual scope:** v2.8 is now the default for v2.8-DNA packs; no-DNA
   packs keep labelled legacy263→808 (synthetic/most current packs
   dna_v28=None until cooked from v2.8 or with_dna_v28). Keep legacy labelled
   and preserve round35 G3 evidence.
3. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
5. **MHR/ANSUR body, hair and face:** macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural; no
   authored maps/parity.
6. **Release:** no G5–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Pre-round35 G3 text says round34 FAIL3/4 or default runtime legacy; the
  round35 candidate PASS receipt supersedes it (G3-1..G3-4 all PASS). Round34
  snapshot `5cf1dc58…` and earlier receipts are historical.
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
  round11 exposes all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/old sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G3 round34 prior](gates/G3-rig-receipt-round34.md)
- [G3-r35 inventory](gates/logs/G3-r35-inventory.txt) · [G3-r35 tree digest](gates/logs/G3-r35-tree-digest.txt) · [G3-r35-player runtime log](gates/logs/G3-r35-player-persona-runtime-tests-20261221T2003Z.log) · [G3-r35-assets log](gates/logs/G3-r35-player-assets-tests-20261221T1950Z.log) · [G3-r35 Studio preview log](gates/logs/G3-r35-editor-dna-v28-preview-tests-20261221T2006Z.log)
- [Player DNA v2.8 runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Studio preview follow-up f666e05](research/g3-3-dna-v28-preview-consumer.md)
- [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)

## Round 37 — G4-1 runtime look document (uncommitted, not re-audited)

[research/g4-1-runtime-look.md](research/g4-1-runtime-look.md):
`foreplay-persona/src/runtime_look.rs` adds typed
`RuntimeLookDocument` from `MhpkgLookSpec::to_runtime_look()`: 26 layers /
158 active fields / 13 texture roles on the MC Tina look fixture; layer values
are typed (`Scalar/Integer/Bool/Text/Color`), masks (freckles · 8 accents ·
eyes/makeup types/eyelashes), requested-resolution + explicit-override texture
roles, lossless partition of all 359 authored leaves (158 active + 201
inactive context), explicit unavailable `tears`/`wetness`. `to_skin_complexion_params`
remains compatibility-only, not called by the document. Tests
`cargo test -p foreplay-persona --lib runtime_look` → 2 passed, 0 failed.
**Still G4 FAIL pending re-audit; no shader/render consumer claimed.**
