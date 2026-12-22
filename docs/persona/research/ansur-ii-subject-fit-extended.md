# ANSUR II → MHR per-subject fit: expanded cohort + new held-out measures (round 19)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Continues:** [ansur-ii-subject-fit-pilot.md](ansur-ii-subject-fit-pilot.md) (round 18) ·
[ansur-ii-landmark-operator.md](ansur-ii-landmark-operator.md) (round 17) ·
A3 in [anatomy-research.md](anatomy-research.md)

**Status:** expanded from n=20 to a **disjoint n=40** cohort (20M/20F) and added
three new held-out circumferences (thigh, calf, wrist) plus definition-adjacent
limb-length comparators. The original width/depth improvement **replicates in
the larger cohort in aggregate** (mean median 4.96→2.45 cm; mean P90
11.68→4.30 cm), but chest breadth's **median** error gets worse (6.35→7.43 cm)
even though its P90 improves (26.7→9.6). The new held-out circumferences are
mixed: thigh improves strongly (4.75→2.41 cm median), calf barely moves
(2.05→2.01) and wrist barely moves (1.88→1.82). **A3 still not passed.**
Remaining ANSUR gaps (flexed biceps/forearm, knee/elbow circumference, neck
height anchor, shoulder surface landmarks) are documented below.

**Round-20 follow-up:** [ansur-ii-learned-prior.md](ansur-ii-learned-prior.md) learns a 6-input ridge map from a new round-16 training cohort to the 31 latents; direct prediction nearly matches the per-subject fit on both held-out cohorts.

**Artifacts**

- Probe/solver: [`scripts/probe_persona_ansur2_subject_fit_extended.py`](../../../scripts/probe_persona_ansur2_subject_fit_extended.py)
- Aggregate receipt: [ansur-ii-subject-fit-extended.json](ansur-ii-subject-fit-extended.json)
- Pin test: [`crates/foreplay-persona/tests/ansur_ii_subject_fit_extended_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_subject_fit_extended_probe.rs)
- This report; round-18 parent: [ansur-ii-subject-fit-pilot.md](ansur-ii-subject-fit-pilot.md)

No runtime changes. Raw ANSUR rows and official MHR arrays stay local; the
receipt has aggregates only, no subject ids or per-subject rows.

---

## 1. Sample, solver, no changes to the fit targets

- **Expanded cohort:** n=40 (20 male + 20 female), from the round-16 heldout
  pool, per-sex stature-stratified decile-centre ranks; stature range
  **150.1–189.7 cm**. It is **fully disjoint** from the round-18 n=20 pilot
  (`overlap_with_round18_pilot_n = 0`); the 20-subject result is not folded in.
- **Same solver/targets as round 18:** fit identity20 + 11 skeleton body-scale
  parameters = **31 free variables** (official MHR bounds, identity ±3) to
  **stature + chest + waist + hip** measured by the round-17 ANSUR-height
  surface-loop operator. `scipy.optimize.least_squares` trf, prior 0.05,
  x_scale jac, diff_step 1e-5, max_nfev 60, stature-matched skeleton start.
- **40 / 40 fits converged** (max training residual: median 0, P90 0.003,
  max **0.017 cm**); total 708 s; nfev max 60. Bounds-hit counts:
  `scale_foot_length:min` 17, `scale_neck_length:max` 7,
  `scale_shoulder_width:max` 5, `scale_uplegs:min` 3, `scale_neck_length:min`
  1, `scale_spine_length:max` 1, `scale_spine_length:min` 1.
- **No cross-subject model/learned prior, no subject train/heldout split.**
  Per-subject generative fit only. All 40 are from the round-16 heldout pool.

---

## 2. Does the round-18 width/depth improvement replicate? Mostly yes.

Neutral → fitted **median / P90 absolute error in cm** (n=40), fitted median
relative % after. (Neutral = identity20=0/skeleton0 at the same subject
landmark planes; heldout fields never in the objective.)

| heldout width/depth | neutral med / P90 | fitted med / P90 | fitted median rel% |
| --- | ---: | ---: | ---: |
| chest breadth | 6.35 / 26.73 → **7.43 / 9.61** | 7.43 / 9.61 | 26.0 % |
| chest depth | 1.86 / 5.13 → **1.64 / 2.41** | 1.64 / 2.41 | 6.5 % |
| waist breadth | 6.74 / 11.39 → **0.83 / 2.88** | 0.83 / 2.88 | 2.7 % |
| waist depth | 6.32 / 10.56 → **1.82 / 3.24** | 1.82 / 3.24 | 7.8 % |
| hip breadth | 6.42 / 10.91 → **1.95 / 3.91** | 1.95 / 3.91 | 5.6 % |
| buttock depth | 2.07 / 5.36 → **1.05 / 3.75** | 1.05 / 3.75 | 4.5 % |

**Aggregate comparison**

| | round 18 (n=20) | round 19 (n=40) |
| --- | ---: | ---: |
| mean of per-field medians, before → after | 4.652 → 2.491 cm | **4.961 → 2.451 cm** |
| mean of per-field P90, before → after | 12.491 → 4.123 cm | **11.681 → 4.301 cm** |
| fields improved, median | 6/6 | **5/6** |
| fields improved, P90 | 6/6 | **6/6** |

So the overall width/depth gain reproduces and is not an n=20 artefact. But
the per-field median claim does **not**: with 40 subjects **chest breadth
median error worsens 6.35→7.43 cm** (P90 still improves strongly 26.7→9.6).
The other five fields improve on median; all six improve on P90. After fit only
`waist_breadth` has median relative ≤3 %, and no width/depth field has P90 ≤6 %
(fitted P90: chest breadth 32.5 %, chest depth 9.7 %, waist breadth 9.7 %,
waist depth 14.6 %, hip breadth 11.5 %, buttock depth 16.0 %). The ANSUR chest
breadth is compressed at maximal inspiration — a definition caveat that is
largest exactly where the residual is largest.

---

## 3. New held-out circumferences (not used in any fit)

All three are measured on the fitted MHR state with new proxy operators; none
was in the objective. Before/after median and P90 absolute error (cm), fitted
median relative % after, and subjects improved (of 40).

| new held-out circumference | before med / P90 | after med / P90 | after median rel% | improved subjects |
| --- | ---: | ---: | ---: | ---: |
| thigh | 4.75 / 11.27 → **2.41 / 7.28** | 2.41 / 7.28 | 4.1 % | 28/40 |
| calf | 2.05 / 6.47 → **2.01 / 3.81** | 2.01 / 3.81 | 5.2 % | 23/40 |
| wrist | 1.88 / 3.25 → **1.82 / 3.21** | 1.82 / 3.21 | 11.2 % | 32/40 |

- mean of the three per-field medians **2.891 → 2.083 cm**; mean P90
  **6.998 → 4.766 cm**; all three improve the median and P90 summaries.
- But the center is carried by **thigh** (median 4.75→2.41, −49 %); calf
  median is essentially flat (2.05→2.01, 1.8 % lower) and wrist barely moves
  (1.88→1.82, 2.9 % lower). Their P90s improve (calf 6.47→3.81), so there is
  some tail improvement.
- **No new circumference meets A3**: after fit the best median relative is
  thigh 4.1 % (needs ≤3 %); no field has P90 ≤6 % (calf 10.8 %, thigh 10.9 %,
  wrist 21.4 %).

**How the new measures were defined (and why they are proxies)**

- **wrist**: plane through the MHR `r_wrist` joint centre with normal =
  `lowarm→wrist` axis; select the loop nearest the joint (the other loop is
  body). ANSUR `wristcircumference` is a tape perpendicular to the forearm at
  the stylion. This matches the perpendicular plane, but the stylion point is
  not identified. (ANSUR `wristheight` was unusable: MHR's rest arm pose puts
  the wrist joint at y≈110 cm, not the ANSUR ~85 cm hanging-wrist height; a
  horizontal slice at wristheight lands on the torso.)
- **calf**: maximum horizontal leg-loop perimeter over 24 levels from
  `lateralmalleolusheight + 0.5` to `kneeheightmidpatella − 0.5`. ANSUR calf
  is the maximum horizontal circumference; our scan approximates the maximum.
- **thigh**: maximum leg-loop perimeter (only while `loop_count ≥ 2`, i.e. the
  two legs are separate) over 20 levels from `kneeheightmidpatella + 2` to
  `crotchheight − 0.5`. ANSUR thigh is at the **gluteal furrow**; the dataset
  has no gluteal-furrow height column, so this is a scanned-max proxy, not the
  exact landmark level.

---

## 4. Limb lengths and shoulders — definition-adjacent, not a gate

From fitted MHR skeleton joint origins: upper arm = mean(uparm→lowarm), lower
arm = mean(lowarm→wrist), arm total = sum; compared with ANSUR surface
`acromionradialelength` / `radialestylionlength` / their sum. Shoulder joint
span (uparm_l ↔ uparm_r) is compared only descriptively with ANSUR
`biacromialbreadth`.

| comparator | before med / P90 (cm) | after med / P90 (cm) | improved subjects |
| --- | ---: | ---: | ---: |
| upper arm joint vs acromion–radiale | 6.07 / 8.62 | 6.07 / 8.52 | 7/40 |
| lower arm joint vs radiale–stylion | 1.95 / 4.12 | 1.95 / 4.12 | 18/40 |
| arm total joint vs surface sum | 4.17 / 9.83 | 4.17 / 9.83 | 2/40 |
| shoulder joint span vs biacromial | 4.08 / 7.55 | 3.35 / 6.20 | 28/40 |

- Arm joint lengths are essentially unchanged by the girth fit (median errors
  identical before/after); only the shoulder joint span moves (28/40 improved).
  This is expected because the fit objective has no limb-length target and the
  identity/girth geometry mostly leaves arm-scale skeleton controls alone.
- These comparisons are **not** like-for-like: joint origins are not the
  acromion/radiale/stylion surface landmarks; shoulder joint span is not
  biacromial (acromion tips) or bideltoid (deltoid surface margin). They are
  diagnostics only, not pass/fail evidence and not counted in the aggregate.

### Dataset / definition gaps (important for "8-name gate")

- **biceps and forearm circumference** in ANSUR are **flexed-pose** measures
  (elbow 90°, fist clenched, maximum effort). The MHR here is a rest-pose
  mesh; those two names cannot be matched without posing MHR and are not
  implemented.
- ANSUR II public CSVs contain **no knee or elbow circumference** column.
- **neck circumference** has no associated infrathyroid height column; without
  a landmark anchor we did not construct a proxy (would be another definition
  guess).
- **shoulder breadth**: ANSUR has biacromial and bideltoid but MHR has no
  acromion or deltoid surface landmark; no like-for-like operator. Joint span
  is only a descriptive comparator (above).
- Also untouched: exact omphalion / chest-point / buttock-point surface
  vertices, breathing/posture/tape compression, and the remaining A3 heldout
  lengths. So the 8-name gate is not yet covered: of the candidate names this
  round added **thigh, calf, wrist** as heldout proxies; the rest are gaps or
  descriptive-only.

---

## 5. Bottom line

1. **Original width/depth improvement holds in a disjoint 40-subject cohort**
   in aggregate: mean median 4.96→2.45 cm, mean P90 11.68→4.30 cm. That is the
   strongest positive result so far. It is not universal: chest breadth median
   error gets worse (6.35→7.43) even though its P90 improves 26.7→9.6.
2. **New heldout circumferences are mixed**: thigh improves strongly
   (4.75→2.41 median), calf/wrist barely improve in central tendency though
   their P90 tails improve. No new circumference meets the A3 thresholds.
3. **Limb lengths do not respond to the girth fit** (joint lengths unchanged);
   shoulder joint span improves but is not a valid shoulder definition
   comparator. No learned cross-subject prior or second-stage fit was tried;
   all 40 fits are still per-subject with the same weak L2 prior and 31 free
   variables for 4 targets (under-determined).
4. **A3 remains open.** We now have 9 aggregate heldout fields across 40 new
   subjects (6 width/depth + 3 circumferences); the gate needs definition-like
   measurements and 8 named heldout measures. The unresolved definitions/cuts
   are listed in §4.

---

## 6. Reproduce

Local-only prerequisites: `/tmp/ansur2` CSVs, `/tmp/mhr-common/rig.npz`,
`/tmp/mhr-lod1/lod1.npz`, SciPy 1.18.1 at `/tmp/mhr-probe-scipy`
(`pip install -q --target /tmp/mhr-probe-scipy scipy==1.18.1`).

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_subject_fit_extended.py --n-per-sex 20
cargo test --locked -q -p foreplay-persona --test ansur_ii_subject_fit_extended_probe
```

The run took 708 s (40 fits). The follow-up takes `--n-per-sex 20` by default;
the deterministic selection and the same hash-checked loader are used. The
receipt is aggregate only.

## 7. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_subject_fit_extended.py` | expanded cohort + new heldout measures + limb comparators |
| `docs/persona/research/ansur-ii-subject-fit-extended.json` | aggregate receipt |
| `docs/persona/research/ansur-ii-subject-fit-extended.md` | this report |
| `crates/foreplay-persona/tests/ansur_ii_subject_fit_extended_probe.rs` | pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
