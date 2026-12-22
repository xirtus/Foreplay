# Native Rust MHR static evaluator — A2 mapping end-to-end parity

**Executed:** 2026-12-20 CST · **Owner:** `anatomy-research`
**Follows:** [humanoit-macro-mapping.md](humanoit-macro-mapping.md) (A2 state) ·
[mhr-identity-parity-probe.md](mhr-identity-parity-probe.md) (identity parity)

**Round-22 follow-up:** [mhr-static-document-cli.md](mhr-static-document-cli.md) wires `CharacterDocument.evaluate_humanoit_macro` through the `super-persona` CLI and adds the 18,439→19,455 UV-split map plus OBJ preview output.

**Artifacts**

- Rust evaluator: [`crates/foreplay-persona/src/mhr_static.rs`](../../../crates/foreplay-persona/src/mhr_static.rs)
- Tests: [`crates/foreplay-persona/tests/mhr_static_parity.rs`](../../../crates/foreplay-persona/tests/mhr_static_parity.rs)
  (env-gated parity + release timing) and 4 unit tests in `mhr_static`
- 69-case vertex reference: [mhr-static-parity-fixture.json](mhr-static-parity-fixture.json)
  (318 KB, derived; 64 sampled vertices + bbox/centroid + sums per case)
- Probe receipt: [mhr-static-evaluator-probe.json](mhr-static-evaluator-probe.json)
- Module declarations / re-exports: `crates/foreplay-persona/src/lib.rs`
  (added `mhr_static`)

---

## 1. Result

**PASS.** The native Rust evaluator reproduces the official PyTorch MHR
v1.2.2 rest path on **all 69 Humanoit macro cases**, using the A2
`HumanoitMacroState::mhr_mapping()` output:

| gate | target | measured | pass |
| --- | ---: | ---: | :---: |
| sampled vertex parity (69 cases × 64 samples), direct fixture mapping | ≤ 0.5 mm | **7.01e-7 m** worst | ✅ |
| same, end-to-end state → `mhr_mapping()` → evaluator | ≤ 0.5 mm | **7.01e-7 m** worst | ✅ |
| **all** vertices: 69 × 18,439 (local full reference) | ≤ 0.5 mm | **9.537e-7 m** worst | ✅ |
| release timing, 18,439 vertices, all_max case | ≤ 5 ms | **median 0.732 ms** (0.416–1.262 ms) | ✅ |
| numpy evaluator vs official torch reference (69 cases) | — | **4.578e-5 cm** max = 4.578e-7 m | ✅ |

The timing gate is a **median** gate: run 1 had median 0.793 ms (min 0.415,
one scheduler outlier max 6.690 ms); run 2 had 0.732 ms median (min 0.416,
max 1.262). The receipt records both runs including the outlier.

No CharacterDocument, command, Studio, or Player wiring. No pose correctives.
No official model arrays committed.

---

## 2. What the evaluator does

`MhrStaticModel::load(rig_npz, lod1_npz)` reads the official local arrays with
a small self-contained NPZ/NPY reader (using the crate's existing `zip`
dependency). It reads the numeric arrays the rest path needs and **never
reads `corrective_blendshapes`** (664 MB):

- `rig.npz`: `parameter_transform` (889×321), `joint_offsets` (127×3),
  `joint_prerotations` (127×4), `fk_indices` (2×266), `fk_sizes` (4, sums to
  266), `inverse_bind_pose` (127×8).
- `lod1.npz`: `base_shape` (18,439×3), `shape_vectors` (117×18,439×3 — only
  the first 45 identity vectors are retained), `skin_indices` (18,439×8),
  `skin_weights` (18,439×8).

The existing `body_controls_base.rs` GLB parser exposes only rest POSITION /
NORMAL / TEXCOORD in the 19,455 UV-split order and explicitly excludes skin
weights and morph targets; it is not sufficient for a skeleton/skin path. The
new module reads the official NPZ arrays in the native 18,439 order, and the
already-verified vertex map in `mhr-identity-parity-probe.json` remains the
bridge to the GLB order.

Evaluation is a port of `mhr/_torch_rig.py`'s rest path:

1. `rest = base_shape + Σ identity[i] × shape_vectors[i]` (identity 0..45,
   skipping exact zero coefficients);
2. `joint_parameters = parameter_transform · model_parameters` (the transform's
   last 117 columns are zero-padded by the official forward);
3. local joint state: translation = param + offset, rotation =
   `joint_prerotations * euler_xyz(rx, ry, rz)`, scale = `2^param6`
   (upstream `exp(ln2·scale)`);
4. fixed-order FK through `fk_indices`/`fk_sizes`;
5. LBS with `inverse_bind_pose`, using weights > 1e-5 (4 non-zero LOD1
   influences, 8 slots).

Output units are **metres** (`×0.01`), Y-up, in **official LOD1 vertex order
(18,439)** — not the 19,455 UV-split GLB order. `joint_states_cm` is exposed for
diagnostics. `evaluate(identity45, model_parameters204)`,
`evaluate_identity_skeleton(identity45, skeleton68)`, and
`evaluate_mapping(&HumanoitMhrMapping)` are the public entry points.
`MhrStaticModel::vertex_count()` / `joint_count()` report 18,439 / 127.

Data is validated on load: expected array shapes, FK sizes summing to 266, u16
index ranges, non-finite input rejection, length checks for identity/model
parameters.

---

## 3. Reference and how parity was checked

**Reference fixture.** The official pip `mhr 1.2.2` package with `torch 2.16.0`
(CPU) was loaded with `MHR.from_files(lod=1, wants_pose_correctives=False)` and
run in 4-case batches over the 69 Humanoit macro cases from
`humanoit-macro-parity-fixtures.json` (default, all min/max, 29 single
min/max, 8 random). Pose zero, correctives off. Python numpy reference
(`MhrEval` from the identity probe) vs torch over all 69×18,439 vertices:
**max abs 4.578e-5 cm**, mean 2.73e-6 cm.

The committed derived fixture stores **64 sample vertex indices** (evenly
spaced 0..18,438) per case in metres, plus bbox min/max, centroid and
`sum_norm2` per case. The full all-vertex reference
(`69×18,439×3` f32 metres, 15.27 MB) stayed in `/tmp` only and is not committed;
the probe receipt records its local SHA-256.

**Running the Rust test with local assets.**

```sh
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
FOREPLAY_MHR_STATIC_FULL_REFERENCE_F32=/tmp/mhr-static-reference-f32.bin \
cargo test --locked -q -p foreplay-persona --test mhr_static_parity -- --nocapture
```

- 69 cases, direct fixture identity/skeleton → `evaluate_identity_skeleton`:
  worst sample error **7.010e-7 m**; bbox checks pass.
- 69 cases, `humanoit-macro values → HumanoitMacroState → mhr_mapping() →
  evaluate_mapping`: worst **7.010e-7 m** (this is the actual A2 end-to-end).
- With the optional full reference: worst over **all 69×18,439 vertices
  = 9.537e-7 m**.
- Without the env vars the test prints a skip message and returns; CI without
  official data does not fail. That is intentional: the model is not shipped.
  The vertex fixture is derived data, not asset bytes.

Timing is measured only in release (`if cfg!(debug_assertions) { skip }`):
median of 30 runs after 5 warm-ups on the `all_max` case (largest active set),
18,439 vertices. see §1 for both runs. The assertion is `median <= 5 ms`.

---

## 4. What this does *not* cover

1. **Pose correctives.** The rest path does not use the MHR sparse MLP or the
   3000×18,439×3 LOD1 corrective tensor. `model_parameters[0..136]` are
   accepted (the parameter transform is linear) but pose deformation will not
   match MHR beyond the no-corrective path. A2 leaves pose zero, so the A2
   path is in scope and verified.
2. **No CharacterDocument / command / Studio / Player wiring.** The evaluator
   is a library module + tests + docs only.
3. **No automatic skeleton-limit policy.** As reported in
   [humanoit-macro-mapping.md](humanoit-macro-mapping.md), the raw A2 mapping
   can exceed six release skeleton limits in edge cases. This evaluator is
   numerically faithful and does not clamp; the caller must apply
   `mhr_skeleton_limits::MhrSkeletonLimitPolicy`.
4. **NPZ loading requires unpacked NPZ files.** It does not open the outer
   `mhr-assets-v1-lod1.zip`. The caller extracts `rig.npz`/`lod1.npz` (as the
   Python probes do). The model arrays are not vendored or shipped.
5. **No claim about the 9 inactive macro controls.** This evaluator covers the
   `parameters.js` mapping only; the A2 scope is unchanged (20/29 controls
   active at that layer).
6. Rest-pose vertex parity is not a validation of body-type realism or
   silhouette. ANSUR II held-out validation remains pending.

---

## 5. Files changed this round

| file | role |
| --- | --- |
| `crates/foreplay-persona/src/mhr_static.rs` | new evaluator, NPZ/NPY reader, 4 unit tests |
| `crates/foreplay-persona/src/lib.rs` | `pub mod mhr_static` + re-exports |
| `crates/foreplay-persona/tests/mhr_static_parity.rs` | env-gated 69-case parity + release timing gate |
| `docs/persona/research/mhr-static-parity-fixture.json` | derived vertex reference (64 samples/case + bbox/centroid/sum) |
| `docs/persona/research/mhr-static-evaluator-probe.json` | probe receipt |
| `docs/persona/research/mhr-static-evaluator.md` | this report |
| `docs/persona/research/anatomy-research.md` | follow-up line |
