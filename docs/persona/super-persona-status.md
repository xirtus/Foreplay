# Super Persona status

**Snapshot:** 2026-12-21 **11:15 CST**, round-34 status refresh (after the
round-33 G3 rig audit). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1 and G2 are candidate PASS, unsigned. G3 is FAIL — 2 PASS / 1 PARTIAL
FAIL / 1 FAIL: G3-2 PASS, G3-4 PASS, G3-1 FAIL (partial: face passes),
G3-3 FAIL.** No signed G3 candidate; **no G4 claim**.

> **Round-34 follow-up (after this snapshot):** G3-3 has an opt-in Player
> runtime route in `foreplay-player/src/persona_runtime.rs`: DNA-attached
> slots evaluate through `DnaV28Rig::evaluate_for_tier`; no-DNA slots keep the
> legacy `pack.rig_solver.evaluate_into` path. `cargo test -p foreplay-player --lib
> persona_runtime` → 8 passed (3 new parity tests; face/body reference DNA).
> See [player-dna-v28-runtime.md](player-dna-v28-runtime.md). The G3-1 body
> oracle and pack-carried DNA remain open.

**The two G3 blockers are concrete:**
1. **Body numeric oracle is unrecorded** — G3-1's face oracle passes exactly
   (LOD0 33,845 vertices / 9 meshes; errors 4.77e-7–5.96e-7 m), but G3-1 also
   requires a body FK/LBS skinned-position oracle. The body evaluator/joint
   tests pass, but **no checked-in full body LOD0 skinned-position oracle dump
   or numeric envelope exists**. The body clause is therefore not established.
2. **Main runtime still uses legacy** — G3-3 fails: there is **no `DnaV28` /
   `dna_v28` reference in `foreplay-render/src`, `foreplay-player/src`,
   `foreplay-editor/src` or `foreplay-core/src`**; only render examples call
   it. `foreplay-player/src/persona_runtime.rs` calls
   `pack.rig_solver.evaluate_into(...)` — the legacy 263→808 PSD path.

G3-2 PASS: DnaV28Character evaluate/skin equals direct evaluator/skin; dirty
ECS matches direct, clean is skipped, failed tier leaves sentinel/dirty intact.
G3-4 PASS: new native MHR LOD1 starter test and cook/reopen digest.
G3-3 also passes six Euler orders, blend-shape copy and explicit ML scope;
G3-4's legacy 263→808 module stays separately labelled.

**25 `SuperPersonaCommand` variants remain covered on all surfaces: CLI 28
`program-*`, harness 30 tools, Studio 25/25.** G2 stays candidate PASS 4/4,
signed:false. No signed G3 candidate; no G4–G8 receipt; no signed gate, parity or release-clearance
claim.

## G3 receipt (round 33)

[G3-rig-receipt.md](gates/G3-rig-receipt.md) / [JSON](gates/G3-rig-receipt.json):
**G3 FAIL — 2 PASS / 1 PARTIAL FAIL / 1 FAIL.** Attempted
2026-12-21T16:45:40Z; recorded 17:14:00Z. Snapshot `84fe4420…` at 17:12:31Z
(4,193 files / 0 missing / 765,897,431 B); HEAD `f1326c7` plus dirty tree;
includes new `g3_native_mhr_lod1_starter.rs` added 17:04Z. Worktree dirty and
unfrozen. No signed candidate; no G4 claim. Inventory:
[G3-r33-inventory.txt](gates/logs/G3-r33-inventory.txt).

### G3-1 — FAIL (partial): face oracle passes exactly; body oracle unrecorded

**Face PASS:** LOD0 = 33,845 vertices / 9 meshes. Direct oracle dump vs Rust
skin_dna_v28 after f32 preview conversion (x×−0.01, y/z×0.01):

| Pose | vertices | max abs error (m) |
| --- | ---: | ---: |
| neutral | 33,845 | 4.76837158203125e-7 |
| blink | 33,845 | 4.76837158203125e-7 |
| smile | 33,845 | 5.9604644775390625e-7 |
| jaw-open | 33,845 | 4.76837158203125e-7 |

This reproduces the recorded 4.77e-7–5.96e-7 m envelope; the `dna_v28` library
suite (36 passed) includes face PSD/joint/skin oracles and the 33,845-vertex/
9-mesh assertions.

**Body PARTIAL / NOT ESTABLISHED:**
`real_body_skinning_uses_quaternion_and_twist_swing_joint_outputs` passes with
30,455 positions and 342×9 joint outputs; the body evaluator oracle test
passes 3,078 joint outputs, nonzero count1232, named counts29/39, RBF prefix
within5e-5. Docs record max differences0.0131 raw-RBF /3.05e-5 with upstream
RBF. **No checked-in full body LOD0 skinned-position oracle dump or numeric
envelope exists**, so the body FK/LBS oracle clause is not established. Gap:
add that comparison/tolerance or narrow the wording to the recorded face
envelope.

### G3-2 — PASS

`dna_v28_runtime::tests::adapter_evaluation_and_skinning_match_direct_calls`:
`DnaV28Character::evaluate/skin` equals direct `DnaV28Evaluator`/`skin_dna_v28`.
`dna_v28_ecs::tests::dirty_v2_8_entity_evaluates_and_clean_entity_is_skipped`:
dirty output equals direct, clean sentinel unchanged and clean flag stays
false. `out_of_range_tier_leaves_dirty_and_output_untouched`: failed tier eval
retains sentinel output and `expression_dirty=true`. In the 36-passed
`dna_v28` library suite.

### G3-3 — FAIL: main renderer/scene does not consume v2.8

**Round 34 (post-audit, NOT re-audited):** a bounded production preview
consumer now exists — `crates/foreplay-editor/src/dna_v28_preview.rs` (editor
library module, not an example) loads the official MC Tina DNA 2.8 fixture
into `DnaV28Character`, calls `evaluate`/`skin`, assembles the LOD0 layout
mesh and renders it via the Persona offscreen wgpu path. Fixture-backed tests:
4 passed (`cargo test -p foreplay-editor --lib dna_v28_preview`); direct
`DnaV28Evaluator` parity max delta 0; legacy `DnaReader` cannot decode the MC
Tina streams (LayerOutOfBounds), so no same-fixture legacy 263→808 run is
possible. Interactive Studio UI and Player main-runtime adoption are **not**
done; G3-3 stays FAIL until re-audited. See
[research/g3-3-dna-v28-preview-consumer.md](research/g3-3-dna-v28-preview-consumer.md).

- **FAIL — main renderer/scene:** no `DnaV28`/`dna_v28` reference in
  `crates/foreplay-render/src`, `crates/foreplay-player/src`,
  `crates/foreplay-editor/src` or `crates/foreplay-core/src`; only
  `foreplay-render/examples/{persona_mc_tina_clay,persona_face_refinement,
  persona_hair_seat_probe}.rs` call it. `foreplay-player/src/persona_runtime.rs`
  lines101–103,188–189 call `pack.rig_solver.evaluate_into(...)`; its module
  header line11 calls this the "Dirty-only 263->808 PSD RigLogic evaluation" —
  the legacy path. Gap: wire `DnaV28Character`/`DnaV28Rig` into the production
  renderer/scene path and add a consumer test; keep legacy labelled.
- **PASS — six Euler orders:** all-six match axis composition, upstream quat
  vectors, round-trip regular/gimbal poses; evaluator accepts all six.
- **PASS — blend-shape copy:** stage copies only the LOD prefix and reports
  zero channels; MC Tina references carry zero channels and return `Some(vec![])`.
- **PASS (scope) — ML limitation:** capabilities push `ML layers are not
  evaluated` when ML controls >0; references have `ml_controls == 0`; docs say
  ML undecoded and not substituted.

### G3-4 — PASS (recorded cooker receipt + reopen digest)

New round-33 `g3_native_mhr_lod1_starter.rs` passed with local
`MHR Full Body Starter.glb`: pins receipt neutral max error
1.091351123250206e-6 m, pose max error 4.772560714627616e-6 m, pose
displacement 0.51806 m, three morph displacements (Body-MHR body 01,
Face-Blink left, Face-Jaw drop); 18,439 source / 19,455 export / 36,874 tris /
126 joints; 20 body +20 head +5 hand identity +72 expression controls;
`pose_correctives=false`. Verifies raw GLB SHA e20b0c23…, receipt SHA
47bb063a…, parses BodyControlBaseMesh twice and both position/index SHA
constants match on reopened — identical digest.

**Legacy 263→808:** `foreplay-persona/src/rig_eval.rs` module docs label
`263->808 RigLogic PSD`; its 6 tests pass. This remains separately labelled
and is why G3-3's main-renderer clause fails.

## Evidence and test counts (reported round 34)

| Check | Result | Scope |
| --- | ---: | --- |
| `foreplay-persona --lib dna_v28` | **36 passed** | round33 G3 |
| `foreplay-persona --lib rig_eval` | **6 passed** | round33 G3 |
| `mhr_static_parity` | **2 passed** | round33 G3 (env NPZ/reference) |
| `mhpkg_mc_tina_reference` | **1 passed** | round33 G3 |
| `g3_native_mhr_lod1_starter` | **1 passed** | round33 G3-4 |
| `mhr_identity_parity_probe` | **3 passed** | round33 G3 |
| `mhr_static_document_cli` | **1 passed** | round33 G3 |
| G3 result | **2 PASS / 1 PARTIAL FAIL / 1 FAIL** | G3-2,G3-4 PASS; G3-1 partial; G3-3 fail |
| G2 (round32) | **candidate PASS 4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | **CLI28 / harness30 tools / Studio25/25** | 25 commands |
| last full persona all-targets | **83 passed, 0 failed, 1 ignored** | round25; no full run round32/33 |

No full `foreplay-persona` all-targets run round33. Worktree dirty/unfrozen.
The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts remain persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18.

## Gate state

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / JSON —
  candidate PASS on `17eeb21f…`, signed:false, owner signature required.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / JSON —
  candidate PASS on `803d2ed1…`, signed:false, same limits as before.
- **G2:** [G2-edit-receipt.md](gates/G2-edit-receipt.md) / JSON — round32
  **candidate PASS 4/4, signed:false**, snapshot `232bcd89…`; G2-1,G2-2
  (minimal-example standard),G2-3,G2-4 PASS. Owner signature required.
- **G3:** [G3-rig-receipt.md](gates/G3-rig-receipt.md) / JSON — round33
  **FAIL 2/4** (2 PASS /1 PARTIAL FAIL /1 FAIL), snapshot `84fe4420…`;
  G3-2,G3-4 PASS; G3-1 FAIL partial; G3-3 FAIL. No signed candidate.
- **G4–G8:** no receipt. No G4 claim.

## Top remaining gates / latest priorities

1. **Fix G3 blockers then re-audit:** (a) add the full body LOD0
   skinned-position oracle comparison/tolerance or explicitly narrow G3-1's
   body clause; (b) wire `DnaV28Character`/`DnaV28Rig` into the production
   renderer/scene path and add a consumer test instead of legacy
   `rig_solver.evaluate_into`; keep legacy labelled. Preserve G3-2/G3-4.
   Then re-audit G3; only then G4–G8.
2. **G0/G1/G2 candidate PASS await owner signatures.** G2 is candidate PASS
   4/4, signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality / MHR-ANSUR body / hair / face:** cloth round22 best
   35/121 fail/35flips, no adopted solver; macro preview rest-only/no
   correctives; ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris
   opt-in/procedural; no authored maps/parity.
5. **Release:** no G4–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round33 G3 statements say an attempt is in progress or no receipt exists;
  [G3-rig-receipt.md](gates/G3-rig-receipt.md) is now the actual G3 FAIL
  receipt. G3 is FAIL as stated above.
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

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
