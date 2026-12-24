# ANSUR II → MHR per-subject fit pilot (round 18)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Continues:** [ansur-ii-landmark-operator.md](ansur-ii-landmark-operator.md) (round 17) ·
[ansur-ii-validation.md](ansur-ii-validation.md) (round 16) ·
A3 in [anatomy-research.md](anatomy-research.md)

**Status: per-subject fitting solver delivered; 20-subject pilot completed;
error improves on independent held-out measures, but A3 is still not passed.**
All 20 fits converge; training targets are met to ≤0.008 cm. Held-out
width/depth improves from mean median 4.65 → 2.49 cm (P90 12.49 → 4.12 cm), and
a leave-one-girth-out check improves median 12.75 → 3.99 cm (P90 26.06 → 15.0
cm). Residuals remain well above A3's ≤3 % median / ≤6 % P90 target, and some
definitions (chest breadth, exact landmarks, shoulders/limbs) remain unresolved.

**Round-19 follow-up:** [ansur-ii-subject-fit-extended.md](ansur-ii-subject-fit-extended.md) repeats the fit on a disjoint n=40 cohort and adds held-out thigh/calf/wrist circumferences plus limb-length comparators.

**Artifacts**

- Solver/pilot: [`scripts/probe_persona_ansur2_subject_fit.py`](../../../scripts/probe_persona_ansur2_subject_fit.py)
- Leave-one-girth-out: [`scripts/probe_persona_ansur2_subject_fit_loo.py`](../../../scripts/probe_persona_ansur2_subject_fit_loo.py)
- Main aggregate receipt: [ansur-ii-subject-fit-pilot.json](ansur-ii-subject-fit-pilot.json)
- LOO aggregate receipt: [ansur-ii-subject-fit-loo-pilot.json](ansur-ii-subject-fit-loo-pilot.json)
- Pin test: [`crates/foreplay-persona/tests/ansur_ii_subject_fit_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_subject_fit_probe.rs)
- This report

No runtime changes. Raw ANSUR rows and official MHR arrays stay in `/tmp`; the
receipts contain aggregates only, no subject ids or per-subject rows.

---

## 1. Pilot sample and what "training/held-out" means here

**Sample:** 20 subjects (10 male + 10 female), all from the round-16 **held-out**
cohort, stratified by sex and stature: within each sex sort the held-out pool by
`(stature_cm, sha256("foreplay-ansur2-r18-pilot|sex|subjectid"))` and take the
10 decile-centre ranks. Stature range of the pilot: **152.0–186.7 cm**. No
subject ids are written to the receipt.

**No cross-subject model is trained.** This is a per-subject generative fit.
"Training subset" here means the four fit-target measurements for each subject
(stature, chest, waist, hip "circumference" — the round-17 surface-loop
operator). "Held-out measures" means the six width/depth measures, which are
never in the objective. We did **not** use a 10-train/10-heldout subject split:
there is no cross-subject parameter to train. All 20 remain held out relative
to the round-16/hand-derived presets.

**Definitions/operator:** identical to round 17. For each subject, the slice
height is MHR floor + that subject's own ANSUR `chestheight`,
`waistheightomphalion`, or `buttockheight`; the contour is the true horizontal
surface loop (largest-perimeter torso loop), not a hull. See
[ansur-ii-landmark-operator.md](ansur-ii-landmark-operator.md) for the bounded
operator and its residual definition gaps.

---

## 2. Solver

Per subject, minimize over `x`:

```
sum_i (measure_i(x) - target_i)^2 + (0.05 * x)^2
targets = [stature_cm, chest_cm, waist_cm, hip_cm]
```

- `x` = **20 identity coefficients** (bounds −3..3) + **11 non-finger skeleton
  body scales**: `scale_spine_length`, `scale_neck_length`,
  `scale_shoulder_width`, `scale_uparms`, `scale_lowarms`, `scale_hip_width`,
  `scale_uplegs`, `scale_lowlegs`, `scale_foot_length`, `scale_r_hands`,
  `scale_l_hands` (all bounds from official MHR `limit_min`/`limit_max`).
  Other skeleton parameters (fingers, eyes, zero-range) fixed at 0.
  → **31 free variables**.
- `scipy.optimize.least_squares`, method trf, `x_scale="jac"`,
  `diff_step=1e-5`, `ftol=xtol=gtol=1e-12`, `max_nfev=60`, prior 0.05
  (same prior/step as the earlier MHR tier fits).
- Initialization: zero identity; the five height-sensitive skeleton scales
  (spine length, neck length, uplegs, lowlegs, foot length) set by bisection on
  a uniform fraction of their bounds to match target stature, then joint
  optimization. (A plain zero start stuck at 176.3 cm for a 182.6 cm subject;
  the stature-matched start reaches it — this mattered.)
- Convergence: 20/20 fits; max absolute training residual **max 0.008 cm**
  (median 0, P90 0.001). `nfev` median 47.5; total 339 s; median 18.0 s/fit.
  Bounds hit counts are small and recorded in the receipt (e.g.
  `scale_foot_length:min` 8 times; it is not a girth driver).
- `scipy 1.18.1` was used from `/tmp/mhr-probe-scipy` (not installed globally).

**Inputs** were measured by the same operator as round 17: for each ANSUR
subject target `stature` is the ANSUR measured stature; target chest/waist/hip
are ANSUR tape circumferences at their own landmark heights. **Fit outputs** are
the MHR skin's measured stature and loop perimeters at those planes.

---

## 3. Results — training and independent held-out widths/depths

### 3.1 Training fit targets (n=20)

| target | neutral median / P90 | fitted median / P90 |
| --- | ---: | ---: |
| stature | 7.40 / 14.42 cm | **0.00 / 0.00** |
| chest | 8.23 / 24.26 cm | **0.00 / 0.00** |
| waist | 15.74 / 25.92 cm | **0.00 / 0.00** |
| hip | 10.45 / 36.38 cm | **0.00 / 0.00** |

Training error is near zero by construction (31 variables, 4 targets), so this
is not evidence of generalization. It does show the solver reaches its targets.

### 3.2 Held-out width/depth measures (never in the objective)

Cells: **neutral median / P90 → fitted median / P90** absolute error (cm), plus
fitted median relative %. Neutral = MHR identity20=0/skeleton0, same per-subject
landmark planes.

| held-out measure | neutral med/P90 → fitted med/P90 (cm) | fitted median rel% |
| --- | ---: | ---: |
| chest breadth | 6.71 / 28.44 → **6.70 / 9.16** | 23.0 % |
| chest depth | 2.61 / 4.59 → **1.13 / 2.74** | 4.6 % |
| waist breadth | 5.84 / 11.06 → **0.96 / 2.24** | 2.9 % |
| waist depth | 4.71 / 10.79 → **2.10 / 3.29** | 8.6 % |
| hip breadth | 6.36 / 14.81 → **2.63 / 4.01** | 7.4 % |
| buttock depth | 1.69 / 5.26 → **1.43 / 3.30** | 5.8 % |

**Aggregate (6 held-out fields):**

- mean of per-field median abs error **4.652 → 2.491 cm** (−46 %);
- mean of per-field P90 abs error **12.491 → 4.123 cm** (−67 %);
- **6 / 6 fields improved** for both median and P90;
- subjects improved per field: chest breadth 13/20, chest depth 14/20, waist
  breadth 19/20, waist depth 17/20, hip breadth 16/20, buttock depth 12/20.

**So the per-subject fit improves independent held-out shape measures** — the
first time in this A3 sequence that a fitted MHR body has beaten the neutral
baseline on measures not used to fit it. It is not an A3 pass: after the fit
only waist breadth has median relative ≤3 %, and no field has P90 ≤6 %
(fitted relative P90: chest breadth 32.7 %, chest depth 11.1 %, waist breadth
6.9 %, waist depth 16.0 %, hip breadth 11.4 %, buttock depth 13.6 %). Chest
breadth remains the worst and barely moves in median (6.71→6.70 cm).

Caveats: widths/depths are ANSUR beam-caliper measures, not identical to
surface x/z extents; ANSUR chest breadth was taken hands-on-hips with tissue
compressed at maximum inspiration. Treat these numbers as **directional
held-out evidence**, not an ANSUR-definition validation.

---

## 4. Leave-one-girth-out held-out check (independent girth)

Because width/depth are not tape circumferences, we ran a second small pilot on
the **same 20 subjects**: withhold one girth from the fit objective per subject
(cycling `chest, waist, hip` by pilot index → chest 7, waist 7, hip 6), fit to
`stature + the other two girths` with the same 31-variable solver, then measure
the withheld girth on the fitted MHR skin and compare with ANSUR.

**Overall (20 withheld girths):**

| | neutral | fitted |
| --- | ---: | ---: |
| median abs error | 12.745 cm | **3.988 cm** |
| P90 abs error | 26.063 cm | **15.000 cm** |
| subjects improved | — | **15 / 20** |

By withheld girth (small n each; do not over-read):

| withheld | n | neutral med/P90 | fitted med/P90 | improved |
| --- | ---: | ---: | ---: | ---: |
| chest | 7 | 9.28 / 24.40 | **4.09 / 8.04** | 5/7 |
| waist | 7 | 17.02 / 19.60 | **7.67 / 16.37** | 6/7 |
| hip | 6 | 12.68 / 38.72 | **3.61 / 15.38** | 4/6 |

All 20 leave-one-out fits converged (max training residual 0.002 cm; nfev max
60; 298 s total). With only 2 girths + stature fitted by 31 free variables, the
problem is heavily under-determined; the prior regularizes it, and the withheld
girth is the only honest generalization test. **Error improves on 15/20
subjects overall, but 5 get worse** (e.g. chest 2.29→4.09, waist 1.87→1.98,
hip 3.09→3.49, hip 11.60→16.03) and the median waist error remains 7.67 cm.
So a per-subject fit helps substantially but is not uniformly reliable and is
not an A3 pass.

---

## 5. What improves, what remains unresolved

**Improves**

- Per-subject identity20+skeleton can fit stature + 3 girths to ≤0.008 cm with
  bounds/prior.
- It generalizes to 6 unseen width/depth measures: mean median 4.65→2.49 cm,
  mean P90 12.49→4.12 cm; all six improve both summary metrics.
- It generalizes to an unseen girth in a rotating leave-one-out check: median
  12.75→3.99 cm, 15/20 subjects improved.

**Still unresolved definitions / limits (this is not A3 closure)**

- **exact surface landmarks**: only the subject's measured vertical landmark
  heights are matched; no omphalion / chest point anterior / buttock point
  vertex is identified. For a different posture or body, the horizontal plane
  may not hit the same anatomical point.
- **respiration, posture, tape tension and soft-tissue compression** are not
  modelled (MHR rest pose; ANSUR chest breadth compressed at maximum
  inspiration). Chest breadth is the worst residual field and barely improves
  in median.
- **shoulder biacromial/bideltoid widths and limb lengths** have no matched
  operator; the A3 eight held-out girth/length list (neck, thigh, calf,
  biceps, forearm, wrist, knee, elbow) is **not** implemented. Only width/depth
  and one held-out girth were evaluated.
- **A3 gate**: after fit, only waist breadth has median relative ≤3 %; no
  width/depth field has P90 ≤6 %; leave-one-out girth median error is 3.99 cm
  and P90 15.0 cm. Not a pass.
- **pilot scale/protocol**: n=20 (10M/10F) stature-stratified decile sample,
  not population-representative; no subject-level train/held-out split (all
  are round-16 heldout; per-subject generative fit has no cross-subject
  parameter); 31 free variables for 4 targets / 3 in LOO makes the fit
  under-determined and prior-dependent; 11 body-scale skeleton params + 20
  identity only (finger/eye/hand scales fixed).
- **next**: implement the remaining landmark-matched held-out measures and
  try a broader sample; then decide whether an ANSUR-trained measurement →
  latent prior (rather than weak L2 prior) improves held-out girths enough to
  pass the A3 gate.

---

## 6. Reproduce

Local-only prerequisites: `/tmp/ansur2` ANSUR CSVs, `/tmp/mhr-common/rig.npz`,
`/tmp/mhr-lod1/lod1.npz`, SciPy 1.18.1 at `/tmp/mhr-probe-scipy` — e.g.
`pip install -q --target /tmp/mhr-probe-scipy scipy==1.18.1`.

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_subject_fit.py --n-per-sex 10
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_subject_fit_loo.py

cargo test --locked -q -p foreplay-persona --test ansur_ii_subject_fit_probe
```

The main pilot took 339 s (20 fits, median 18 s/fit); LOO took 298 s. All
inputs are hash-checked by the underlying loader; receipts are aggregate-only.

## 7. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_subject_fit.py` | per-subject bounded identity20 + 11-skeleton solver and 20-subject pilot |
| `scripts/probe_persona_ansur2_subject_fit_loo.py` | leave-one-girth-out diagnostic on the same 20 subjects |
| `docs/persona/research/ansur-ii-subject-fit-pilot.json` | main aggregate receipt |
| `docs/persona/research/ansur-ii-subject-fit-loo-pilot.json` | LOO aggregate receipt |
| `docs/persona/research/ansur-ii-subject-fit-pilot.md` | this report |
| `crates/foreplay-persona/tests/ansur_ii_subject_fit_probe.rs` | pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
