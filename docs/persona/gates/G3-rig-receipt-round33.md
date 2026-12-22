# G3 — Rig / evaluate / skin — round 33 audit receipt

- **Spec:** [super-persona.md §5 G3](../super-persona.md#g3--rig--evaluate--skin) (lines 734–752).
- **Attempted:** 2026-12-21T16:45:40Z; recorded 17:14:00Z.
- **Result:** **G3 FAIL — 2 PASS / 1 PARTIAL FAIL / 1 FAIL.**
  **G3-2 PASS**, **G3-4 PASS**, **G3-1 FAIL (partial: face passes)**, **G3-3 FAIL**.
  No signed candidate; no G4 claim.
- **Snapshot:** `84fe4420a6ef8516556da3cac93fd3de657376b683714b4f040b5fb1bb08069d`
  at 17:12:31Z (4,193 files / 0 missing / 765,897,431 B); HEAD `f1326c7` plus
  dirty tree; includes new `g3_native_mhr_lod1_starter.rs` added 17:04Z.
- **Receipt:** [G3-rig-receipt.json](G3-rig-receipt.json); inventory
  [G3-r33-inventory.txt](logs/G3-r33-inventory.txt).

## G3-1 — FAIL (partial): face oracle passes exactly; body numeric oracle unrecorded

**Face (PASS):** LOD0 = 33,845 vertices / 9 meshes. Direct oracle dump
`/tmp/persona_dna_v28_skin_probe ... preview /tmp/g3-r33-oracle/face` vs Rust
`target/debug/examples/skin_dna_v28 --lod 0 --pose POSE --write-positions-bin`
after f32 preview conversion (x×−0.01, y/z×0.01):

| Pose | vertices | max abs error (m) |
| --- | ---: | ---: |
| neutral | 33,845 | 4.76837158203125e-7 |
| blink | 33,845 | 4.76837158203125e-7 |
| smile | 33,845 | 5.9604644775390625e-7 |
| jaw-open | 33,845 | 4.76837158203125e-7 |

This reproduces the recorded **4.77e-7–5.96e-7 m** envelope. The `dna_v28`
library suite (36 passed) includes face PSD/joint/skin oracles and the
33,845-vertex/9-mesh assertions.

**Body (PARTIAL / NOT ESTABLISHED):** `real_body_skinning_uses_quaternion_and_twist_swing_joint_outputs`
passes with 30,455 positions and 342×9 joint outputs; the body evaluator oracle
test passes 3,078 joint outputs, nonzero count 1232, named counts 29/39, RBF
prefix within 5e-5. Docs record max differences 0.0131 raw-RBF / 3.05e-5 with
upstream RBF. **No checked-in full body LOD0 skinned-position oracle dump or
numeric envelope exists**, so the bullet's body FK/LBS oracle clause is not
established. Gap: add that comparison/tolerance or narrow the wording to the
recorded face envelope.

## G3-2 — PASS

`dna_v28_runtime::tests::adapter_evaluation_and_skinning_match_direct_calls`:
`DnaV28Character::evaluate/skin` equal direct `DnaV28Evaluator` / `skin_dna_v28`.
`dna_v28_ecs::tests::dirty_v2_8_entity_evaluates_and_clean_entity_is_skipped`:
dirty output equals direct `evaluation_to_persona_output`, clean sentinel is
unchanged and clean flag stays false. `out_of_range_tier_leaves_dirty_and_output_untouched`:
failed tier eval retains sentinel output and `expression_dirty=true`. All in the
36-passed `dna_v28` library suite.

## G3-3 — FAIL (main renderer/scene does not consume v2.8)

- **FAIL — main renderer/scene:** no `DnaV28`/`dna_v28` reference in
  `crates/foreplay-render/src`, `foreplay-player/src`, `foreplay-editor/src`,
  or `foreplay-core/src`. Only `foreplay-render/examples/{persona_mc_tina_clay,persona_face_refinement,persona_hair_seat_probe}.rs`
  call it. `foreplay-player/src/persona_runtime.rs:101-103,188-189` calls
  `pack.rig_solver.evaluate_into(...)`; module header line 11 calls this
  "Dirty-only 263->808 PSD RigLogic evaluation" — the legacy path. Gap: wire
  `DnaV28Character`/`DnaV28Rig` into the production renderer/scene path and
  add a consumer test; keep legacy labelled.
- **PASS — six Euler orders:** `all_six_euler_sequences_match_axis_composition`,
  `..._match_upstream_quat_vectors`, `..._round_trip_regular_and_gimbal_poses`,
  `evaluator_accepts_all_six_upstream_euler_sequences`.
- **PASS — blend-shape copy:** `blend_shape_stage_copies_only_the_lod_prefix_and_reports_zero_channels`;
  MC Tina references carry zero channels and return `Some(vec![])`.
- **PASS (scope) — ML limitation:** capabilities push `ML layers are not
  evaluated` when ML controls >0; references have `ml_controls == 0`
  (`reference_docs_keep_absent_blend_shape_and_ml_data_explicit`); docs say
  ML undecoded and not substituted.

## G3-4 — PASS (recorded cooker receipt + reopen digest)

New round-33 `g3_native_mhr_lod1_starter.rs` passed with local
`MHR Full Body Starter.glb`: pins receipt neutral max error 1.091351123250206e-6 m,
pose max error 4.772560714627616e-6 m, pose displacement 0.51806 m, three morph
displacements (Body-MHR body 01, Face-Blink left, Face-Jaw drop); 18,439 source /
19,455 export / 36,874 tris / 126 joints; 20 body +20 head +5 hand identity +72
expression controls; `pose_correctives=false`. Verifies raw GLB SHA e20b0c23…,
receipt SHA 47bb063a…, parses `BodyControlBaseMesh` twice and both
position/index SHA constants match on reopened — identical digest.

**Legacy 263→808:** `foreplay-persona/src/rig_eval.rs` module docs label
`263->808 RigLogic PSD`; its 6 tests pass. This remains separately labelled (and
is why G3-3's main-renderer clause fails).

## Commands run (round 33)

```sh
cargo test --locked -q -p foreplay-persona --lib dna_v28                    # 36 passed
cargo test --locked -q -p foreplay-persona --lib rig_eval                   # 6 passed
env FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
    FOREPLAY_MHR_STATIC_FULL_REFERENCE_F32=/tmp/mhr-static-reference-f32.bin \
    cargo test --locked -q -p foreplay-persona --test mhr_static_parity    # 2 passed
cargo test --locked -q -p foreplay-persona --test mhpkg_mc_tina_reference  # 1 passed
FOREPLAY_PERSONA_MHR_STARTER="$HOME/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
    cargo test --locked -q -p super-persona --test g3_native_mhr_lod1_starter  # 1 passed
cargo test --locked -q -p foreplay-persona --test mhr_identity_parity_probe    # 3 passed
env ... cargo test --locked -q -p super-persona --test mhr_static_document_cli  # 1 passed
```

Logs: [dna_v28](logs/G3-r33-foreplay-persona-dna-v28-lib-20261221T1651Z.log) ·
[rig+mhr](logs/G3-r33-foreplay-persona-rig-mhr-20261221T1657Z.log) ·
[mc-tina](logs/G3-r33-mhpkg-mc-tina-reference-20261221T1707Z.log) ·
[mhr starter](logs/G3-r33-native-mhr-lod1-starter-20261221T1705Z.log) ·
[identity+CLI](logs/G3-r33-mhr-identity-and-document-cli-20261221T1709Z.log) ·
[oracle comparison](logs/G3-r33-face-oracle-compare.txt).
No full foreplay-persona all-targets run. Worktree dirty/unfrozen.
