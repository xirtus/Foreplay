# MHR v1.2.2 identity parity + City Crowds reach probe — executed result

**Executed:** 2026-12-20 CST · **Owner:** `anatomy-research`
**Preceded by:** [anatomy-research.md](anatomy-research.md) (this is its §7 first step)
**Receipt:** [mhr-identity-parity-probe.json](mhr-identity-parity-probe.json)
**Script:** [`scripts/probe_persona_mhr_identity_v122.py`](../../../scripts/probe_persona_mhr_identity_v122.py)
**Test:** [`crates/foreplay-persona/tests/mhr_identity_parity_probe.rs`](../../../crates/foreplay-persona/tests/mhr_identity_parity_probe.rs)

Read-only probe. No runtime source, no runtime data, and no asset bytes were added.
The official MHR archives were read from local `/tmp` downloads, digest-checked
against the v1.2.2 release, extracted only into a temporary directory, and removed.
Only derived numbers are committed (the receipt is 18,495 bytes).

---

## 1. Verdict

| Gate | Result | Evidence |
| --- | --- | --- |
| 18,439 → 19,455 UV-split vertex map | **PASS** | bijective; 1,003 duplicate clusters, 1,016 extra copies, max cluster 4; max position error **1.359e-7 m** |
| starter's 20 body morphs == official `shape_vectors[0..19]` | **PASS** | 20/20; max abs error **1.144e-7 m** after the ×0.01 unit factor; relative max **1.31e-4** (PC20 is tiny) |
| Bounded least-squares reach to 6 City Crowds target vectors | **PASS, 5 of 6 tiers ≤ 2.0 cm** | 41 of 42 residuals ≤ 2 cm |
| Not reached | 1 tier | **Female/UnderWeight**, shoulder joint span **+3.6746 cm** above target, `scale_shoulder_width` at its release lower limit −0.2 |

**So the first-step question is answered: yes for 5/6, and the single miss is a
published skeleton-parameter limit, not the 20 identity directions.** With
only `scale_shoulder_width` allowed to go from −0.2 to −0.3838 (bounds
temporarily widened to ±0.6), the same tier fits to **max |residual| 0.0001 cm**
while every other measure stays at ~0.0001 cm. That is exact evidence of what
is missing: a shoulder-width control range below the release's −0.2 limit (or
an equivalent new clavicle control). It is not evidence of a body-shape gap.

---

## 2. Inputs and boundary

| input | bytes | sha256 |
| --- | ---: | --- |
| `MHR Full Body Starter.glb` | 9,157,360 | `e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708` |
| `mhr-assets-v1-common.zip` (release v1.2.2) | 241,332 | `e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724` |
| `mhr-assets-v1-lod1.zip` (release v1.2.2) | 24,270,756 | `2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e` |
| `docs/persona/city-crowd-body-shape-ladder.json` | 10,237 | `3ffc7c69ee754fd648a2689bcd03dff6ae8e64480ec00914e5f6dab24e7119c2` |
| `rig.npz` (inside common zip) | 4,517,218 | `58edb549bda280c0c42a991b5d7f623cf5193c95afc524b252bf0c546de276b7` |
| `lod1.npz` (inside lod1 zip, uncompressed) | 692,136,722 | `c49cbd7cb05938c9c650b8f52a267769b23eb3a901c4eba272a66336eedebef4` |

Hashes are re-checked before use. The zip checks fail closed: the probe refuses
to run on a different `common`/`lod1` archive. The starter digest is also pinned
in the receipt and in the Rust test. Ladder target vectors and slice heights
come from the existing [city-crowd-body-shape-ladder.json](../city-crowd-body-shape-ladder.json);
the probe checks its schema and digest.

No MHR npz/GLB, no starter GLB and no City Crowds content are copied into the
repository by this pass. New files = this report, the JSON receipt, the probe
script and one Rust test.

---

## 3. What was actually computed

### 3.1 Vertex map (18,439 LOD1 → 19,455 GLB)

`base_shape * 0.01` (cm→m) matches the GLB `POSITION` extents. Positions were
rounded to 1e-5 m and hash-joined; **221** of the 18,439 rounded keys did not
match exactly because of float rounding at a quantisation boundary, so each got
a nearest-centre fallback over all 18,439 base vertices. The resulting map is
asserted to be a **bijection onto the 18,439 LOD1 vertices**:
18,439 unique positions, 1,003 duplicate clusters, max cluster 4, 1,016 extra
GLB copies. The GLB copies of a cluster carry identical morph deltas (checked
here: duplicate disagreement 0). Max position error: **1.359e-7 m**.

### 3.2 Identity parity (the 20 starter body morphs)

For each of the starter's `Body - MHR body 01..20` sparse morph target
(`POSITION`, 19,455 rows), compare

```
glb_target[i]   vs   shape_vectors[i][source_of_glb] * 0.01
```

| check | result |
| --- | ---: |
| controls compared | 20 |
| max abs error | **1.144e-7 m** (0.000114 mm) |
| per-control max abs error | all 20 = 1.144e-7 m (float32 rounding) |
| per-control relative max error | 3.59e-6 … 1.31e-4 (largest on PC20, which is tiny) |
| unit factor | `shape_vectors` are 100× the GLB metres (×0.01) |

So the starter's 20 generic body morphs **are** the official LOD1 body identity
basis (first 20 of the 117 shape vectors), not an approximate copy. This
also verifies the unit conversion that an eventual Rust evaluator must apply.

### 3.3 Reach fit — definitions

**Evaluator.** `MhrEval` in the probe is a numpy port of MHR v1.2.2's rest path:
`parameter_transform` → per-joint FK (`joint_offsets`, `joint_prerotations`,
Euler-XYZ quaternion, `exp(ln2·scale)`, `fk_indices`/`fk_sizes`) → LBS
(`inverse_bind_pose`, 4-weighted skin). At all-zero parameters the skinned
vertices equal `base_shape` to **3.17e-7 m** (3.17e-5 cm); that is the evaluator
gate. The official PyTorch package was **not** run in this probe; no pose
correctives were used (pose = zero). Identity changes only the surface; the
68 skeleton transforms change the skeleton (as designed by MHR).

**Variables / bounds.**

- 20 body identity coefficients, bounded `[-3, 3]` (README typical range), head
  and hand identity coefficients and all 72 expressions fixed at 0.
- 68 skeleton transforms (parameter indices 136..203, names from `rig.npz`),
  each bounded by the release's own `limit_min`/`limit_max`. 7 have zero range
  and are fixed: `scale_eye_width/height/depth`, `scale_hip_height`,
  `scale_hip_depth`, `scale_knee_knock`, `scale_ankle_height`.
- **81 free variables** = 20 identity + 61 non-zero-range skeleton parameters.
  The finger-length/offset scales remain free but have no gradient for the
  7-vector and stay 0 under the weak prior.

**Measurement vector order** (cm):

`[stature, chest_girth, waist_girth, hip_girth, shoulder_joint_span, upper_arm_length, lower_arm_length]`

- `stature` = skinned rest mesh `y_max − y_min` (the starter body's actual height;
  the City Crowds ladder's `estimated_stature_cm` is an estimate from the
  head-joint height of the garment proxy).
- `chest/waist/hip` = x-z **convex hull perimeter** of the mesh cross-section
  at the tier's **published absolute slice y** (`tier.slices.<name>.y_m`, m).
  The slice operator intersects triangle edges with the plane, then takes the
  convex hull. Triangles with **any** arm-dominant vertex are removed from the
  hull input; arm-dominant = max skin-weight joint name contains one of
  `uparm lowarm wrist thumb index middle ring pinky hand` (same spirit as the
  City Crowds torso-slice filter).
- `shoulder_joint_span` = distance between `l_uparm` and `r_uparm` joint origins.
- `upper_arm_length` / `lower_arm_length` = bilateral mean of
  `uparm→lowarm` and `lowarm→wrist` joint-origin distances.

**Objective.** Unweighted absolute cm residuals +
`prior_weight=0.05` on the 81 free variables, minimised with
`scipy.optimize.least_squares` (`trf`, `x_scale="jac"`, `diff_step=1e-5`,
`max_nfev=60`, `ftol=xtol=gtol=1e-12`). The reported residuals exclude the
prior term. The optimization is started from zero for every tier and is
deterministic on this inputs set. Per-tier solutions are in the receipt only as
a **reach witness** (one of a continuum; 88 params / 7 measurements is
underdetermined). Do not treat the coefficient values as calibrated body-type
parameters.

### 3.4 Post-run evaluator cross-check against the official PyTorch MHR runtime

After the probe receipt was written, the official pip `mhr 1.2.2` package with
`torch 2.16.0` (CPU) was installed in `/tmp` and loaded with
`mhr.MHR.from_files(..., lod=1, wants_pose_correctives=False)`. For the neutral
vector and the fitted vectors of Male/NormalWeight, Female/UnderWeight and
Female/OverWeight (identity20 -> `identity_coeffs[0:20]`, skeleton68 ->
`model_parameters[136:204]`, everything else zero, correctives off):

| evaluated vector | vertices max abs diff (official torch vs numpy) | skeleton state max abs diff |
| --- | ---: | ---: |
| neutral | 3.325e-5 cm | 7.16e-6 |
| Male/NormalWeight fit | 3.437e-5 cm | 7.07e-6 |
| Female/UnderWeight fit | 3.642e-5 cm | 8.54e-6 |
| Female/OverWeight fit | 3.899e-5 cm | 8.04e-6 |

That is 3.3e-7 to 3.9e-7 m — float32/float64 rounding. The numpy evaluator used
for the reach fit is therefore numerically the official v1.2.2 rest path on
these vectors. This check was run outside the probe script after the receipt;
the receipt's own evaluator gate remains the neutral skin check. The official
runtime load did not change the probe's pass/fail.

---

## 4. Fit results (cm)

Residual = measured − target; positive means the fit is larger than target.
Rows use the City Crowds comparison key order.

| tier | stature | chest | waist | hip | shoulder | upper arm | lower arm | max abs | pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| male_under | −0.0001 | −0.0011 | 0.0006 | 0.0000 | 0.0008 | −0.0000 | −0.0000 | **0.0011** | ✅ |
| male_normal | 0.0000 | −0.0032 | 0.0015 | −0.0001 | 0.0023 | 0.0001 | −0.0000 | **0.0032** | ✅ |
| male_over | −0.0000 | 0.0003 | −0.0004 | 0.0000 | **−0.8502** | −0.0001 | −0.0000 | **0.8502** | ✅ |
| female_under | 0.0001 | 0.0001 | 0.0001 | 0.0000 | **+3.6746** | −0.0000 | 0.0001 | **3.6746** | ❌ |
| female_normal | 0.0001 | 0.0000 | 0.0001 | 0.0000 | **+1.2546** | 0.0000 | 0.0001 | **1.2546** | ✅ |
| female_over | 0.0001 | 0.0001 | −0.0001 | −0.0000 | 0.0000 | 0.0000 | 0.0001 | **0.0001** | ✅ |

- Per-measure pass counts (≤2 cm over six tiers): stature 6/6, chest 6/6,
  waist 6/6, hip 6/6, **shoulder span 5/6**, upper arm 6/6, lower arm 6/6.
- Starting neutral error was large: per-tier max |target−neutral| was 9.35,
  7.27, 30.46, 26.84, 20.83, 13.85 cm for the six tiers in the order above.
  The fit is therefore not a trivially reachable target.
- All 20 identity coefficients in every solution stay within `[-3, 3]`
  (largest |coefficient| across all tiers: 1.727). No identity direction is
  at a bound.
- Skeleton bound activity: **male_over** hit `scale_shoulder_width` max +0.2
  (remaining shoulder residual −0.8502 → passes); **female_normal** hit
  `scale_shoulder_width` min −0.2 (+1.2546 → passes); **female_under** hit
  it too (+3.6746 → the only fail); female tiers also hit
  `scale_foot_length` bounds (foot length is not one of the 7 measures).
- `free_variables=81`, `pass_count=5`, `threshold=2.0 cm`, `pass=true`.

### 4.1 The one failure — what is missing

- Failing tier: **Female/UnderWeight**. Only the shoulder joint span is
  outside tolerance: measured **31.1746 cm** vs target **27.5000 cm**
  (+3.6746 cm). All six other measures are within 0.0001 cm of target.
- `scale_shoulder_width` is at its published **lower limit −0.2**
  (parameter 141; `limit_min/limit_max = −0.2/+0.2`). A zero-parameter
  sensitivity check over all 88 variables found **exactly one** variable that
  moves shoulder joint span: `scale_shoulder_width` at **19.988 cm per unit**.
- Counterfactual in the receipt: temporarily widening only that bound to
  `[-0.6, 0.6]` and re-fitting from the failing solution gives
  `scale_shoulder_width = **−0.3838**` and a **0.0001 cm** max residual — a
  full fit.
- Therefore the remaining missing reach is **a wider permitted shoulder-width
  range** (about 0.18 more on the negative side), or an equivalent clavicle /
  shoulder-joint control. It is not a missing identity direction, nor an
  outfit/deformation issue. The release limit is a soft/training limit in MHR;
  exceeding it by this amount is a data decision to make explicitly, not
  something to silently clamp away.
- Note the same bound also caps the small end of female_normal (passes only
  because its target is 29.92 and 31.17 is 1.25 cm away) and the large end of
  male_over (39.17 vs 40.02, 0.85 cm). If the bound is widened, re-check all
  six tiers for bound activations.

---

## 5. Limits / interpretation (do not over-claim)

1. **This is a reach test, not a body-type validation.** It asks whether the
   official 20-body-identity + 68-skeleton parameterization can algebraically
   satisfy the six reference measurement vectors within the release bounds.
   It does not show that the resulting silhouettes look right, that the
   measurement definitions match a tape measure, or that the fit is realistic.
2. **The target vectors are outfit-shell proxies** (jeans + turtleneck +
   loafers convex hull slices) from a reference-only corpus; the background is
   in [body-controls-city-crowds.md](../body-controls-city-crowds.md). The
   probe uses their published slice heights but a **body** cross-section, not a
   garment shell. The City Crowds `_body` meshes were hands only; no true
   body-silhouette comparison exists yet.
3. **Different landmarks.** Slice heights are the City Crowds tier's absolute
   `slices.*.y_m` (m), applied to the MHR mesh. They are not MHR spine joint
   heights; the "stature" here is the MHR mesh y-extent, while the Crowds
   figure is an estimate from a head joint plus 11.5 cm. Shoulder span uses
   MHR `l_uparm`/`r_uparm` origins, the same kind of skeleton-distance
   definition as Crowds, but the two skeletons are not the same rig.
4. **Underdetermined fit.** 81 free variables explain 7 numbers per tier. The
   witness solutions are not unique; a `0.05` prior just picks a small-norm
   one. These coefficients are not calibrated anatomical axes, and no
   coefficient is validated for a new unseen body.
5. **Rest pose only.** Pose is zero; MHR pose correctives (the 3000×18,439×3
   LOD1 tensor) and the 136 pose parameters were not used. The probe says
   nothing about pose-space anatomy or soft-tissue behaviour.
6. **Evaluator gate is neutral only; §3.4 is a post-run cross-check.** The
   numpy evaluator reproduces `base_shape` from the zero pose to 3.17e-7 m
   and a post-run comparison against the official `mhr 1.2.2` PyTorch runtime
   agreed to <=3.9e-5 cm on neutral plus three fitted vectors. The identity
   parity check compares asset arrays directly (not through the evaluator).
7. **No extra claim on arms etc.** The fit lands the other measures at
   near-zero only because the measurement vector was defined as those 7
   numbers; it has not been checked against e.g. thigh, calf, neck or
   silhouette area.

The previous research report's top-3 priorities are unchanged: the static
MHR identity + skeleton path (A1) is now supported by parity evidence; the
Humanoit 29-control layer (A2) and the ANSUR II held-out validation (A3) are
still needed before any "broad body-type parity" claim.

---

## 6. Reproduce

Authoring-side Python only (needs numpy + scipy); no runtime dependency added.

```sh
# A temp install of scipy was used for this run; any scipy >= 1.18 works.
PYTHONPATH=/tmp/mhr-probe-scipy /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_mhr_identity_v122.py \
  --starter "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  --mhr-common-zip /tmp/mhr-common.zip \
  --mhr-lod1-zip /tmp/mhr-lod1.zip
```

Or with `FOREPLAY_PERSONA_MHR_STARTER`, `FOREPLAY_MHR_COMMON_ZIP`,
`FOREPLAY_MHR_LOD1_ZIP` set and no flags. The script verifies both zip digests,
extracts `rig.npz` and `lod1.npz` into a tempdir, writes
`docs/persona/research/mhr-identity-parity-probe.json`, and exits non-zero if
the identity parity or reach gate fails. This run took 307.6 s (81-variable
finite-difference least squares is the bulk; the six solves took ~294 s;
male_under/male_normal ended at ~0.001–0.003 cm after the 60-evaluation budget).

Test (no assets or Python needed; reads the committed receipt only):

```sh
cargo test --locked -q -p foreplay-persona --test mhr_identity_parity_probe
# 3 passed
```

The test pins the input digests, the vertex-map counts and error, the 20/20
identity errors, the 5/6 reach result, the Female/UnderWeight shoulder
bound failure and the relaxed-bound counterfactual.

---

## 7. Receipt field map (for follow-up automation)

| receipt path | content |
| --- | --- |
| `vertex_map.*` | counts, bijective flag, max position error, 221 fallback keys |
| `identity_parity.per_control_max_abs_error_m[0..19]` | per-body-identity parity error |
| `fit.order` | 7-measure order used in every vector |
| `fit.tiers[i].target_cm` / `measured_neutral_cm` / `measured_fit_cm` / `residual_cm` | 7-vectors per tier |
| `fit.tiers[i].identity20`, `.skeleton`, `.skeleton_at_limit` | bounded reach witness |
| `fit.pass_count`, `.pass`, `.failing_tiers` | 5 / true / `["Female/UnderWeight"]` |
| `fit.failure_analysis` | worst measure, sensitivity list, the shoulder limit counterfactual |
| `evaluator.neutral_skin_max_abs_error_m` | 3.1715598430182013e-7 |
| `inputs.*` | digests and byte sizes of the local-only inputs |
