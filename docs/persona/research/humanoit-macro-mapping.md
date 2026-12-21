# A2 — Humanoit 29-control MHR body macro layer (implemented, scoped)

**Executed:** 2026-12-20 CST · **Owner:** `anatomy-research`
**Preceded by:** [anatomy-research.md](anatomy-research.md) A2 ·
[identity parity probe](mhr-identity-parity-probe.md)

**Artifacts**

- Rust module: [`crates/foreplay-persona/src/humanoit_macro.rs`](../../../crates/foreplay-persona/src/humanoit_macro.rs)
- Limit policy (opt-in shoulder extension): [`crates/foreplay-persona/src/mhr_skeleton_limits.rs`](../../../crates/foreplay-persona/src/mhr_skeleton_limits.rs)
- Upstream-JS parity fixture: [humanoit-macro-parity-fixtures.json](humanoit-macro-parity-fixtures.json)
- Geometry probe: [humanoit-macro-probe.json](humanoit-macro-probe.json) ·
  [`scripts/probe_persona_humanoit_macro_v122.py`](../../../scripts/probe_persona_humanoit_macro_v122.py)
- Tests: 8 tests in `humanoit_macro` + 3 in `mhr_skeleton_limits` (all pass)

---

## 1. Verdict and honest scope

**Implemented:** a *separate* Rust state for Humanoit's 29 named MHR body
macros, with range validation and exact JSON parity to the pinned upstream
`parameters.js` mapping. It is not 29 new ids in the 128-control registry and
it does not alter any `BodyControlState` name, range or evaluation.

| gate | result |
| --- | --- |
| 29 controls, names/groups/ranges/default match upstream `controls` table | **PASS** |
| Rust `mhr_mapping()` equals pinned upstream JS for 69 cases (45 identity + 68 skeleton each) | **PASS** — every value within 2e-5 abs (test bound); fixture run by Node |
| Separate state, no id collision with the 128 registry | **PASS** (tested; 128 registry unchanged) |
| Geometry effect through the ported mapping alone | **20 of 29 controls move geometry** |
| All 29/29 move geometry | **NO** — 9 are no-ops in the parameter layer only; other upstream layers own them |
| Wired into `CharacterDocument`, commands, Studio, Player | **NO** — deliberately not in this round |

The 9 controls that do **nothing** through `parameters.js → MHR identity/skeleton`
are: `height`, `chest`, `ankles`, `footWidth`, `arch`, `forearms`, `wrists`,
`neckWidth`, `headSize`. Humanoit applies these in other layers:
`height` in the outer uniform scale to target stature; `chest`, `ankles`,
`footWidth`, `arch`, `forearms`, `wrists`, `neckWidth` in `shape.js` local
sculpt fields (with joint/skin region masks); `headSize` through the
`headScale` argument. Those layers are **not ported here**. So this is the
A2 *parameter-mapping core*, not a complete 29-control body system. The
`affects_mhr_parameter_layer` spec flag carries that truth to UI/tests.

Also not ported: upstream `configure()`'s six pose writes for its A-pose
(`p[34]`, `p[44]`, `p[51]`, `p[56]`, `p[60]`, `p[65]`). `pose` is all zero in
this mapping. Upstream's `shape.js` sculpt, `forefoot.refine`, `alignLips`,
`fair` and the height rescale are outside this module too.

> **Default is not neutral.** Humanoit's own default is `height=173`, all
> others `0`; the mapping then gives `identity[0] = −0.1` (the constant term in
> upstream `id[0]`). The state reproduces upstream defaults exactly. It is
> **not** the MHR zero-identity state; an evaluator must not treat an
> all-default macro state as a no-op.

---

## 2. What was implemented

### 2.1 Separate state

`foreplay_persona::humanoit_macro` (re-exported at the crate root):

- `HumanoitMacroId` (29 variants, serde names exactly upstream: `torsoLength`,
  `upperArms`, ...), `HumanoitMacroGroup`, `HumanoitMacroSpec`,
  `HUMANOIT_MACRO_SPECS`.
- `HUMANOIT_BODY_MACRO_SCHEMA = "foreplay.persona.humanoit-body-macro/1"`,
  pinned `HUMANOIT_BODY_MACRO_REVISION`. Sparse overrides, `default`.
- `HumanoitMacroState::{value,set,reset,reset_all,override_count,overrides,
  normalized_values,mhr_mapping}`. Range checks: height 145–210, all others
  −100..100, step 1, ± non-finite rejected. Unknown fields and wrong schema
  are rejected on deserialization. Setting a value to the default removes
  the override.
- `HumanoitMhrMapping { identity_coefficients: [f32; 45],
  model_parameters: [f32; 204] }`. `model_parameters[0..136]` is zero pose;
  skeleton is `[136..204]`. Helpers `body_identity20()`, `skeleton68()`,
  `shoulder_width_parameter()`.
- `HUMANOIT_MHR_IDENTITY_INDICES` (19: 0..12, 20..24, 40) and
  `HUMANOIT_MHR_MODEL_INDICES` (12: 139..146, 149, 150, 152, 153) document
  exactly which MHR parameters the mapping may write.

It is a **different Rust type** from `BodyControlState`. A unit test looks up
every macro name in `BodyControlRegistry` and asserts none exists and that
`BodyControlRegistry::len() == 128`; the body-control schema string is
untouched.

### 2.2 Mapping and provenance

Port of `azakhary/humanoit` at
`29ef3b4d429ff6211194d36fe369158e784d0e1c`, `src/body/parameters.js`:
the `controls` table, `normalized()` (height in cm; others × 0.01) and the
`configure()` shape writes. `parameters.js` SHA-256
`eb051a46a1129c15a168217407127385e8b2f7069688c8c8cbcd16d41238507`.
Humanoit code is MIT, Copyright (c) 2026 Avetis Zakharyan and Humanoit
contributors. The complete MIT notice is in the module header (as required by
the licence); Humanoit's character models/artwork are **not** covered or
copied. `src/body/pose-data.js`
(`a431701608b54ab019fc29e6c6b672c5732eff7917dccf44b058e0158aff9a6a`) is
referenced only by the upstream pose path, which is not ported.

The Rust formula uses f64 intermediates and f32 output arrays, mirroring the
upstream JS numbers → `Float32Array` stores (including the p[153] read-back
before p[152] is written).

### 2.3 Parity fixture (upstream JS, 69 cases)

The committed fixture was produced by running Node on the pinned upstream
`parameters.js` and calling `configure(normalized(values), 'a', p, id)`.
`identity` is the 45-float32 array; `skeleton` is `model_parameters[136..204]`
only. It contains:

- `default`; `all_min`; `all_max`;
- `single_min_<id>` and `single_max_<id>` for all 29 controls (58 cases);
- 8 deterministic pseudo-random states (same generator in the generator
  script, seeds 0..7).

The Rust test loads all 69 cases, builds the state through the public API and
compares **all 45 identity + all 68 skeleton values**, plus asserts only the
documented indices can be non-zero and pose stays zero. All pass. This is also
how the 20-active/9-inactive split was independently checked: the Rust
`affects_mhr_parameter_layer` flags agree with the JS sweep.

---

## 3. Geometry probe — what the 20 active controls actually do

`scripts/probe_persona_humanoit_macro_v122.py` consumes the fixture and runs
the MHR rest-pose numpy evaluator from the identity probe (full 45 identity
coefficients; skeleton 68; pose zero; correctives off). It uses the
Male/NormalWeight fixed slice heights for a 7-measure vector:
`[stature, chest_girth, waist_girth, hip_girth, shoulder_joint_span,
upper_arm_length, lower_arm_length]` (cm).

Default-state measurements: **172.681, 104.851, 91.211, 105.985, 35.172,
25.680, 27.000 cm**.

Per control, `single_min` and `single_max` vs default (vertex value =
maximum Euclidean vertex displacement, mm; measure value = max |Δ| of the
7-vector, cm):

| control | group | parameter-layer active | max vertex Δ mm | max measure Δ cm |
| --- | --- | :---: | ---: | ---: |
| `height` | Body | **no** | 0.00 | 0.00 |
| `frame` | Body | yes | 23.61 | 8.55 |
| `fullness` | Body | yes | 81.55 | 35.65 |
| `muscle` | Body | yes | 16.44 | 4.54 |
| `shoulders` | Torso | yes | 27.48 | 5.50 |
| `chest` | Torso | **no** | 0.00 | 0.00 |
| `bust` | Torso | yes | 4.40 | 0.42 |
| `waist` | Torso | yes | 1.48 | 0.25 |
| `hips` | Torso | yes | 15.21 | 3.12 |
| `seat` | Torso | yes | 2.00 | 0.24 |
| `depth` | Torso | yes | 3.78 | 0.68 |
| `torsoLength` | Torso | yes | 74.00 | 9.23 |
| `legLength` | Legs | yes | 115.69 | 10.25 |
| `thighLength` | Legs | yes | 31.29 | 0.51 |
| `thighs` | Legs | yes | 0.87 | 0.15 |
| `knees` | Legs | yes | 0.87 | 0.24 |
| `calves` | Legs | yes | 1.56 | 0.12 |
| `ankles` | Legs | **no** | 0.00 | 0.00 |
| `footLength` | Legs | yes | 16.01 | 0.03 |
| `footWidth` | Legs | **no** | 0.00 | 0.00 |
| `arch` | Legs | **no** | 0.00 | 0.00 |
| `armLength` | Arms | yes | 71.46 | 3.92 |
| `upperArms` | Arms | yes | 1.39 | 0.10 |
| `forearms` | Arms | **no** | 0.00 | 0.00 |
| `wrists` | Arms | **no** | 0.00 | 0.00 |
| `handSize` | Arms | yes | 23.67 | 0.00 |
| `neckLength` | Head | yes | 22.50 | 2.15 |
| `neckWidth` | Head | **no** | 0.00 | 0.00 |
| `headSize` | Head | **no** | 0.00 | 0.00 |

Reading:

- **20/29 active; 9/29 zero in this layer.** All 20 active controls move
  geometry (vertex delta > 0.01 mm) and all 9 inactive are exactly zero in
  both vertex and 7-measure space — not a silent tolerance. So the 29/29
  expectation from the pre-probe plan is **not** met by this layer alone.
- The largest extremes (`legLength` 116 mm, `fullness` 82 mm, `torsoLength`
  74 mm, `armLength` 71 mm) are full-body skeleton/identity changes; some
  torso controls are subtle at ±100 (`thighs`, `knees` 0.87 mm, `waist`
  1.48 mm, `calves` 1.56 mm). The probe JSON has the full 7-vector deltas at
  both ends for every control.
- `handSize` moves geometry (23.7 mm) but not the 7 measures (none is a hand
  measure); `footLength` moves the feet and only stature/measure slightly
  (0.03 cm). That is expected for the chosen 7-vector, not a no-op.
- `shoulders` max moves the shoulder span +5.50 cm; this is the parameter
  that also drives `scale_shoulder_width` beyond the release limit (below).
- Inactive ownership (from the report and upstream code): `height` ⇒ outer
  height rescale; `chest`, `ankles`, `footWidth`, `arch`, `forearms`,
  `wrists`, `neckWidth` ⇒ `shape.js` local sculpt (requires six skin/joint
  region masks); `headSize` ⇒ `headScale`.

---

## 4. The shoulder-width reach extension (evidence-gated, opt-in)

`foreplay_persona::mhr_skeleton_limits` adds a **policy**, not a range edit:

```rust
pub enum MhrSkeletonLimitPolicy {
    #[default] ReleaseV122,                         // (-0.2, 0.2) unchanged
    ReleaseV122WithShoulderReachExtension,          // (-0.39, 0.2) — opt-in only
}
```

- `SHOULDER_WIDTH_RELEASE_MIN/MAX = -0.2 / 0.2`, `SCALE_SHOULDER_WIDTH_MODEL_PARAMETER_INDEX = 141`
  (skeleton index 5). `MhrSkeletonLimitPolicy::default()` is the release policy.
- The opt-in policy only widens the **lower** bound to −0.39 (rounded outward
  from the parity probe's −0.3838 fit). The upper bound stays +0.2 because
  Male/OverWeight remained within 2 cm at +0.2.
- Evidence is constant-linked to
  `mhr-identity-parity-probe.json`'s `fit.failure_analysis`:
  Female/UnderWeight shoulder residual **+3.6746 cm** at release −0.2; relaxed
  fit at −0.3838 had max residual 0.0001 cm. A unit test reads that JSON and
  asserts these values and that the extension excludes/enables the right side.
- Nothing calls the extension implicitly. No body-control bound changed. The
  probe's own verdict remains **5/6 with Female/UnderWeight failing at the
  release limit**; this policy is available only to an explicit caller that
  opts in.

**Not a general licence for A2 outputs.** The A2 mapping is eager and
upstream-faithful; it can itself exceed release skeleton limits. In the
fixture cases it exceeds **6** of the 68 skeleton limits (e.g. all-max
`scale_shoulder_width = 0.458`, release ±0.2; `scale_uplegs = 0.837` vs ±0.5;
`scale_ankle_height = −0.186` vs release 0; `scale_foot_length = −0.147` vs
±0.1; hand scales 0.202 vs ±0.2). The module **does not clamp** these; a
caller/evaluator must apply a limit policy explicitly. The shoulder
extension here answers only the one measured reach miss (Female/UnderWeight),
not all A2 limit questions.

---

## 5. Tests / commands

```sh
cargo test --locked -q -p foreplay-persona --lib humanoit_macro        # 8 passed
cargo test --locked -q -p foreplay-persona --lib mhr_skeleton_limits   # 3 passed
cargo test --locked -q -p foreplay-persona --test mhr_identity_parity_probe  # unchanged, 3 passed
```

The unit tests cover: upstream control table equality (29 names/labels/groups/
ranges/defaults), 69-case upstream JS parity, the 20/9 active split, enum/
name/schema/range validation, serde round-trip, no collision with the 128
registry, default not zero-identity, and the probe receipt.

Geometry probe (authoring-only; needs the local MHR zips, numpy; ~3.4 s + 692 MB
temporary extraction):

```sh
python3 scripts/probe_persona_humanoit_macro_v122.py
```

It verifies the MHR zip digests with the identity probe's constants and writes
[humanoit-macro-probe.json](humanoit-macro-probe.json) (20.5 KB, derived numbers
only). No official MHR data in the repo.

---

## 6. What is deliberately *not* done / next

1. **No engine wiring.** `HumanoitMacroState` is a library state only (module +
   re-export + tests). It is not in `CharacterDocument`, `SuperPersonaCommand`,
   Studio UI or Player. Adding it needs a schema/command decision first.
2. **The other 9 controls** need Humanoit `shape.js` fields (region masks from
   MHR skin weights + joint ids), `headScale`, and the outer height rescale.
   Porting those is a real next piece if 29/29 is required; until then the
   active flag marks them as not active here.
3. **Native Rust MHR identity/skeleton evaluator.** The identity probe in the
   previous round is Python-only; until a Rust rest evaluator consumes
   `HumanoitMhrMapping.identity_coefficients` / `model_parameters`, this state
   cannot render a character. That is the natural next implementation slice —
   it also covers the `identity parity` win.
4. **Limit policy for A2 outputs.** Six skeleton limits are exceeded by the
   raw A2 mapping in fixture edge cases (see §4). Decide whether to validate
   against release limits, apply the evidence-gated shoulder extension, or
   cap values; do not silently clamp.
5. **Held-out anthropometric validation (ANSUR II) still pending.** This probe
   demonstrates exact parity with Humanoit's mapping and honest active scope;
   it is not a body-type validation.
