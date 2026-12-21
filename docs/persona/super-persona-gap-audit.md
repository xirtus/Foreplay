# Super Persona gap audit

**Snapshot:** 2026-12-21 **11:15 CST**, round-34 status refresh (after the
round-33 G3 rig audit). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1 and G2 are candidate PASS, unsigned. G3 is FAIL — 2 PASS / 1 PARTIAL
FAIL / 1 FAIL: G3-2 PASS, G3-4 PASS, G3-1 FAIL (partial: face passes), G3-3
FAIL.** No signed G3 candidate; **no G4 claim**.

> **Round-34 follow-up (after this snapshot):** the G3-3 main-runtime gap has
> an opt-in fix in `foreplay-player/src/persona_runtime.rs`. Slots with
> `dna_v28: Some(DnaV28Rig)` route dirty evaluation through
> `DnaV28Rig::evaluate_for_tier`; no-DNA slots keep the legacy
> `pack.rig_solver.evaluate_into`. Tests:
> `cargo test -p foreplay-player --lib persona_runtime` → 8 passed (3 new
> canonical v2.8 parity tests). See
> [player-dna-v28-runtime.md](player-dna-v28-runtime.md). The round-33 G3
> receipt is unchanged; G3-1 body oracle and the pack-carried DNA question
> remain open.

**G3 blockers:**

1. **Body numeric oracle unrecorded:** G3-1's face oracle passes exactly
   (33,845 vertices /9 meshes; errors4.77e-7–5.96e-7 m). The body evaluator and
   joint-output tests pass, but **no checked-in full body LOD0
   skinned-position oracle dump or numeric envelope exists**, so the body
   FK/LBS oracle clause is not established.
2. **Main runtime uses legacy:** G3-3 fails — no `DnaV28`/`dna_v28` reference in
   `foreplay-render/src`, `foreplay-player/src`, `foreplay-editor/src` or
   `foreplay-core/src`; only render examples call it.
   `foreplay-player/src/persona_runtime.rs:101-103,188-189` calls
   `pack.rig_solver.evaluate_into(...)` — the legacy 263→808 PSD path (module
   header line11 calls it "Dirty-only 263->808 PSD RigLogic evaluation").

**25 `SuperPersonaCommand` variants covered on all surfaces: CLI 28
`program-*`, harness 30 tools, Studio 25/25.** G2 remains candidate PASS 4/4,
signed:false. No signed G3 candidate; no G4–G8 receipt; no parity or release-clearance claim.

## Evidence run (reported round 34)

```text
G3: attempted 2026-12-21T16:45:40Z; recorded 17:14:00Z
snapshot 84fe4420… at17:12:31Z (4,193 files/0 missing/765,897,431 B)
HEAD f1326c7 + dirty tree; includes g3_native_mhr_lod1_starter.rs added17:04Z
RESULT: G3 FAIL — G3-2 PASS, G3-4 PASS, G3-1 FAIL(partial), G3-3 FAIL
foreplay-persona --lib dna_v28             36 passed
foreplay-persona --lib rig_eval            6 passed
mhr_static_parity                          2 passed
mhpkg_mc_tina_reference                    1 passed
g3_native_mhr_lod1_starter                1 passed
mhr_identity_parity_probe                 3 passed
mhr_static_document_cli                  1 passed
NO full foreplay-persona all-targets run round33; worktree dirty/unfrozen
G2 round32 candidate PASS4/4 signed:false; snapshot232bcd89…; focused56,Studio41,harness20
exposure CLI28/harness30 tools/Studio25;25 command variants
last full super-persona all-targets83 passed/1 ignored (round25)
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7 (library252/7),super62/1,assets86,
licence-boundary1,Python rights18. No full all-targets run. G3 audit snapshot
dirty/unfrozen.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | G0 [receipt](gates/G0-baseline-receipt.md) `17eeb21f…`; G1 [receipt](gates/G1-import-receipt.md) `803d2ed1…` (four bullets). | Both signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; owner signatures; no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`, attempted16:22:48Z/recorded16:43:00Z; G2-1,G2-2(minimal-example),G2-3,G2-4 PASS; 25 variants all CLI28/harness30/Studio25; focused56,Studio41,harness20; audit refresh3 files,--check0. | Owner signature required; candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — FAIL2/4 (round33)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md)/JSON: snapshot `84fe4420…` at17:12:31Z (4,193 files/0 missing/765,897,431 B),HEADf1326c7+dirty; G3-2 PASS,G3-4 PASS,G3-1 FAIL(partial),G3-3 FAIL; no signed candidate. | G3-1 body oracle; G3-3 main runtime; then re-audit G3; then G4–G8. |
| **G3-1 — FAIL (partial): face PASS, body NOT ESTABLISHED** | Face LOD0 33,845 vertices/9 meshes: neutral4.76837158203125e-7, blink4.76837158203125e-7, smile5.9604644775390625e-7, jaw-open4.76837158203125e-7 m max abs after f32 preview conversion. `dna_v28` library36 passed includes face PSD/joint/skin oracles and vertex/mesh assertions. Body: `real_body_skinning_uses_quaternion_and_twist_swing_joint_outputs` passes with30,455 positions/342×9 joint outputs; body evaluator oracle3,078 joint outputs,nonzero1232,named29/39,RBF prefix within5e-5; docs record maxima0.0131 raw-RBF/3.05e-5 upstream RBF. | **No checked-in full body LOD0 skinned-position oracle dump or numeric envelope exists** — body FK/LBS oracle clause not established. Add comparison/tolerance or narrow wording to recorded face envelope. |
| **G3-2 — PASS** | `dna_v28_runtime::tests::adapter_evaluation_and_skinning_match_direct_calls` (DnaV28Character evaluate/skin equals direct evaluator/skin); `dna_v28_ecs::tests::dirty_v2_8_entity_evaluates_and_clean_entity_is_skipped` (dirty equals direct, clean sentinel unchanged, flag stays false); `out_of_range_tier_leaves_dirty_and_output_untouched` (sentinel output and expression_dirty=true). In36-passed dna_v28 suite. | This bullet passes; preserve evidence. |
| **G3-3 — FAIL: main renderer/scene does not consume v2.8** | Main-runtime check FAIL: no DnaV28/dna_v28 reference in render/player/editor/core src; only render examples call it; player persona_runtime.rs:101-103,188-189 calls pack.rig_solver.evaluate_into (legacy 263→808 PSD; module header line11). PASS: all six Euler orders (axis composition, upstream quat vectors, round-trip regular/gimbal, evaluator accepts all six); blend-shape copy only LOD prefix/zero channels Some(vec![]); ML scope pushes `ML layers are not evaluated`, references ml_controls0. | Wire DnaV28Character/DnaV28Rig into production renderer/scene path; add consumer test; keep legacy labelled. Then re-audit. |
| **G3-3 round34 bounded preview consumer (not re-audited)** | [g3-3-dna-v28-preview-consumer.md](research/g3-3-dna-v28-preview-consumer.md): producer module `foreplay-editor/src/dna_v28_preview.rs` consumes owned `DnaV28Character::evaluate/skin` for the official MC Tina face/body DNA 2.8 (33,845 face positions/9 meshes,30,455 body positions), assembles layout mesh, renders clay RGBA; direct DnaV28Evaluator parity 0 delta; 4 fixture tests pass. | Legacy same-fixture 263→808 solver blocked: `DnaReader` LayerOutOfBounds on both 2.8 and 2.5 author DNA; no Studio UI checkbox/Player main-runtime wiring yet → G3-3 still FAIL pending re-audit. |
| **G3-4 — PASS (cooker receipt + reopen digest)** | Round33 `g3_native_mhr_lod1_starter.rs` passes with local `MHR Full Body Starter.glb`: neutral max1.091351123250206e-6m,pose max4.772560714627616e-6m,pose displacement0.51806m,three morph displacements;18,439 source/19,455 export/36,874 tris/126 joints;20 body+20 head+5 hand identity+72 expression controls; pose_correctives=false; raw GLB SHAe20b0c23…,receipt SHA47bb063a…; parses BodyControlBaseMesh twice and position/index SHA match on reopened (identical digest). Legacy rig_eval.rs 263→808 docs labelled; its6 tests pass. | This bullet passes; preserve. Legacy stays separate and is why G3-3 main-runtime clause fails. |
| **Round32 exposure** | CLI28 `program-*`,harness30 tools,Studio25/25 cover all25; G2 candidate PASS. Round30 was24/26/21 for audited21. | Export_character_document remains method-only/no transport reference; simpler deeper scopes partial. |
| **Deeper capability scope beyond G2 minimal standard** | G2 minimal families all exist: source AttachCharacterDocument; identity SetBodyControls/SetIdentitySculpt/SetHumanoitMacro; rig facepose; look ReplaceLook; groom set/clear; garment set/clear; animation set/clear; provenance rights ledger+export. | Partial depth remains: source/import plans; anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers; groom editing (guide/strand/width/colour/group/LOD/collision/cards); garment layer/seams/grading/fit/cloth params/simulation/render binding; animation retarget/face curves/keyframe playback; notice/export policy/generic publish. |
| **Cloth / ANSUR / face / hair / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;defaults unchanged. ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails. v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired. Hair LOD1 Studio-only; H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G4–G8 not attempted/no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **Fix G3 blockers then re-audit.** (a) Add the full body LOD0
   skinned-position oracle comparison/tolerance (or explicitly narrow G3-1's
   body clause to the recorded face envelope). (b) Wire `DnaV28Character`/
   `DnaV28Rig` into the production renderer/scene path and add a consumer test
   instead of legacy `rig_solver.evaluate_into`; keep legacy labelled.
   Preserve G3-2/G3-4. Only after G3 passes, move to G4–G8.
2. **G0/G1/G2 candidate PASS await owner signatures.** G2 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Deepen capabilities beyond G2's minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
5. **MHR/ANSUR body, hair and face:** macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural;
   no authored maps/parity.
6. **Release:** no G4–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Pre-round33 G3 notes describing an ongoing attempt are superseded by the
  actual [G3-rig-receipt.md](gates/G3-rig-receipt.md) (FAIL2/4).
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round33](gates/G3-rig-receipt.md)
- [G3-r33 inventory](gates/logs/G3-r33-inventory.txt) · [face oracle comparison](gates/logs/G3-r33-face-oracle-compare.txt)
- [G3 native MHR starter](mhr-native-starter.md) · [Animation round31](super-persona-g2-2-round31.md) · [CharacterDocument](character-document.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
