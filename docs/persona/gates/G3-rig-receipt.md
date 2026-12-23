# G3 — Rig / evaluate / skin — round 35 candidate PASS receipt

- **Spec:** [super-persona.md §5 G3](../super-persona.md#g3--rig--evaluate--skin).
- **Attempted:** 2026-12-21T19:21:15Z; recorded 20:19:00Z.
- **Result:** **G3 PASS (candidate), signed:false — all four bullets PASS.**
  G3-1 PASS, G3-2 PASS, G3-3 PASS, G3-4 PASS. Owner signature required.
  Previous: [round 34](G3-rig-receipt-round34.md) (3 PASS / 1 FAIL).
- **Snapshot:** `0b38690478615d98bcfe7908b12886733517fc88bfbfb90c3f94d4ef67ddca88`
  at 20:15:59Z (4,621 files / 0 missing / 805,649,787 B); HEAD
  `4ebd99e8ca93ba94a934fb30b8efd7083087eaba` (clean tree at commit). Not frozen.
- **Receipt:** [G3-rig-receipt.json](G3-rig-receipt.json).

## What changed in round 35

- **Default Player path:** `cook_persona_pack_from_dna` now detects a v2.8 DNA
  stream and delegates to `cook_persona_pack_from_dna_v28` (persona_pack.rs
  ~289–290). FPPERS01 **v3** carries an optional canonical `dna_v28` payload
  (v2 packs still read with `dna_v28=None`; 64 MiB cap; `with_dna_v28`).
  `PersonaResidentSlot::from_pack` now delegates to `try_from_pack`, which reads
  `pack.dna_v28` and calls `attach_dna_v28`; an invalid embedded payload returns
  Err (no silent legacy downgrade). `update_resident` then routes `Some(rig)`
  through `DnaV28Rig::evaluate_for_tier`; only no-DNA packs use the legacy
  `pack.rig_solver` fallback (labelled).
- **Studio:** `dna_v28_preview` production module + opt-in
  `super_persona_dna_v28_preview` checkbox (default false) now loads MC Tina
  DNA 2.8 into `DnaV28Character`, evaluate/skin, LOD0 layout + existing wgpu
  Clay path. This is an additional production consumer, not the default path.
- New tests: `cooked_v28_pack_auto_attaches_dna_default_and_survives_restart`
  proves cook → auto-attach → `update_resident` equals DnaV28Rig → FPPERS v3
  reopen re-attaches → corrupt DNA returns Err not legacy fallback. Player
  `persona_runtime` **9 passed**; assets `persona_pack` **5 passed**; Studio
  `dna_v28_preview` filter **5 passed** (4 module + 1 checkbox test).

## G3-1 — PASS

Face LOD0 33,845 vertices / 9 meshes: direct OpenRigLogic oracle rerun gives
neutral/blink/jaw-open **4.76837158203125e-7 m**, smile
**5.9604644775390625e-7 m** (recorded 4.77e-7–5.96e-7 m envelope).

Body LOD0: direct oracle run on `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna`
gives **30,455 vertices / 91,365 floats**, max abs **4.76837158203125e-7 m**
(42,884 differing floats; tolerance ≤1.0e-6 m) — same measured envelope.
All four oracle preset names yield the same body input (body raw controls do
not match face presets), so this is a neutral body full-mesh case. Body
evaluator stats pass (3,078 joints, nonzero 1232, named 29/39, RBF prefix
<5e-5). **Non-envelope caveat recorded:** deterministic raw body gives joint
max 0.013106346130371094 and skinned max 0.09169268608093262 m vs oracle
(upstream RBF FMA contraction; documented 3.05e-5 joint with upstream RBF).
Evidence [G3-r34-body-oracle-compare.txt](logs/G3-r34-body-oracle-compare.txt).

## G3-2 — PASS

Direct `DnaV28Character::evaluate/skin` equals direct evaluator/skin; dirty ECS
`DnaV28Rig` output equals direct `evaluation_to_persona_output`; clean sentinel
untouched; out-of-range tier failed evaluation keeps old output and leaves
`expression_dirty` true (36 `dna_v28` library tests, round 34 unchanged).

## G3-3 — PASS

- **Main Player production consumer:** `cook_persona_pack_from_dna` auto-routes
  DnaV28 input to `cook_persona_pack_from_dna_v28`; FPPERS01 v3 embeds
  `dna_v28`; `from_pack`→`try_from_pack` auto-attaches `DnaV28Rig`;
  `update_resident` uses `DnaV28Rig::evaluate_for_tier` for `Some(rig)` and only
  uses legacy for no-DNA packs. The old unconditional legacy default is gone for
  v2.8 packs. No silent fallback for a pack declaring invalid DNA.
- **Studio:** opt-in 5-test DNA preview UI path, default false (default MHR
  body-controls/macro preview unchanged).
- Six Euler-order tests and blend-shape copy test pass; ML limitation explicit
  (`ML layers are not evaluated` when ML controls >0; refs `ml_controls == 0`).
- **Residual scope:** legacy 263→808 fallback remains for no-DNA packs
  (labelled); synthetic/most current packs have `dna_v28=None` until cooked
  from v2.8 or `with_dna_v28`; this is a labelled fallback, not a v2.8 path.

## G3-4 — PASS

Unchanged: new round-33 MHR starter test (neutral 1.091e-6, pose 4.773e-6 m,
three morphs; 18,439→19,455 verts / 36,874 tris / 126 joints; raw+receipt SHA
and reopened position/index digests identical; `pose_correctives=false`).
Legacy 263→808 labelled and `rig_eval` 6 tests pass separately.

## Round-35 verification

| Run | Result |
| --- | ---: |
| [Player `--lib persona_runtime`](logs/G3-r35-player-persona-runtime-tests-20261221T2003Z.log) | **9 passed**, 0 failed |
| [assets `--lib persona_pack`](logs/G3-r35-player-assets-tests-20261221T1950Z.log) | **5 passed**, 0 failed |
| [Studio `--lib dna_v28_preview`](logs/G3-r35-editor-dna-v28-preview-tests-20261221T2006Z.log) | **5 passed**, 0 failed (4+1) |

Round-34 oracle/starter/36-test evidence remains in the receipt/logs. Inventory:
[G3-r35-inventory.txt](logs/G3-r35-inventory.txt); digest
[G3-r35-tree-digest.txt](logs/G3-r35-tree-digest.txt). No full all-targets run.
Candidate is unsigned; owner signature required; no legal clearance. No G4 claim.
