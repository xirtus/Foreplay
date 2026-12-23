# ANSUR II → MHR learned measurement→latent map (round 20)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Continues:** [ansur-ii-subject-fit-extended.md](ansur-ii-subject-fit-extended.md) (round 19) ·
[ansur-ii-subject-fit-pilot.md](ansur-ii-subject-fit-pilot.md) (round 18) ·
A3 in [anatomy-research.md](anatomy-research.md)

**Status: first cross-subject generalizable model tested on held-out adults.
A single linear ridge map from sex + 4 standardized tape measures to the 31
latent coefficients reproduces most of the per-subject fit's held-out
width/depth improvement, without any per-subject optimization at test time.
A3 is still not passed.**

Headline (round-19 n=40 heldout cohort): held-out width/depth mean median
error **4.961 → 2.509 cm** (direct ridge) vs **2.451 cm** for the per-subject
optimizer and **4.961 cm** neutral; mean P90 **11.681 → 5.124** vs 4.301 cm
per-subject. A second independent check on the round-18 n=20 cohort gives
median **2.456** vs 2.491 per-subject (neutral 4.652), P90 4.811 vs 4.123
(neutral 12.491). New held-out circumference mean median: **1.904 cm** direct
ridge vs 2.083 per-subject (neutral 2.891). But no width/depth field meets
A3's ≤3 % median / ≤6 % P90 gate; direct-map stature P90 on n=40 is 1.50 cm
(>1 cm criterion). Definitions and the 8-name gate remain unresolved.

**Round-21 follow-up:** [ansur-ii-learned-prior-refit.md](ansur-ii-learned-prior-refit.md) tests a learned-prior refit (matches baseline, fixes stature) and the [8-name feasibility report](ansur-ii-eight-measure-feasibility.md) explains what the current data cannot measure.

**Artifacts**

- Training-cohort fits: [`scripts/probe_persona_ansur2_train_prior_fit.py`](../../../scripts/probe_persona_ansur2_train_prior_fit.py)
- Learned mapping/evaluation: [`scripts/probe_persona_ansur2_learned_prior.py`](../../../scripts/probe_persona_ansur2_learned_prior.py)
- Training receipt: [ansur-ii-train-prior-fits.json](ansur-ii-train-prior-fits.json)
- Learned-model receipt: [ansur-ii-learned-prior.json](ansur-ii-learned-prior.json)
- Pin tests: [`crates/foreplay-persona/tests/ansur_ii_learned_prior_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_learned_prior_probe.rs)
- This report

No runtime changes. Training latents live only in `/tmp`; receipts contain
aggregate-only results with no subject ids or per-subject rows.

---

## 1. Learned-model experiment

### 1.1 Training cohort (new; from round-16 training split)

- **n=40** (20 male + 20 female) from the round-16 **training** split
  (`heldout=false`); never used for the round-18/19 heldout evaluations.
  Per-sex stature-stratified decile-centre ranks, salt
  `foreplay-ansur2-r20-train`; stature range **150.6–189.7 cm**.
- Each training subject was fitted with the **same** 31-variable solver as
  rounds 18/19: identity20 + 11 skeleton body scales to stature + chest + waist
  + hip, prior 0.05, scipy least_squares trf, `x_scale=jac`, `diff_step=1e-5`,
  `max_nfev=60`, with the stature-matched skeleton start.
- **40/40 converged**; max training residual median 0, P90 0.001, max
  **0.015 cm**; total 855.5 s; nfev max 60. Bounds-hit counts: foot_length:min
  18, foot_length:max 4, neck_length:max 4, shoulder_width:max 3,
  uplegs:min 1. All 40 latent vectors were written only to
  `/tmp/ansur2-r20-train-latents.npz`.
- Training-latent distribution: e.g. `identity_00` mean −0.692, sd 0.588;
  `scale_spine_length` mean 0.084, sd 0.343; `scale_uplegs` mean −0.215,
  sd 0.242. Four coordinates (`scale_uparms`, `scale_lowarms`,
  `scale_r_hands`, `scale_l_hands`) had sd 0 — the baseline girth solver never
  moves them. The full 31 mean/sd vectors are in the receipt.

### 1.2 The mapping (ridge)

Features: `[intercept, sex_male, z(stature), z(chest), z(waist), z(hip)]`
(z-scored with training-overall mean/sd = [169.210, 98.505, 88.110, 100.678]
cm and sd [9.054, 8.662, 11.726, 6.172]). Outputs: the 31 latent
coefficients. Closed-form ridge, weights shape 6×31.

**λ selected only on the training cohort** by 5-fold CV, scoring width/depth
reconstruction error after applying the predicted latents (not heldout):

| λ | CV width/depth mean median (cm) |
| ---: | ---: |
| 0.1 | **2.389** (selected) |
| 1 | 2.472 |
| 10 | 2.917 |
| 100 | 4.314 |

At test time: predict latent from sex + the same four measures, clip to the
official free-variable bounds (17 / 1240 coordinates clipped on n=40; 6 / 620
on n=20), then evaluate MHR skin with the same round-17 landmark operator and
round-19 width/depth + wrist/calf/thigh operators. **No per-subject fitting
or iteration is performed for the direct-ridge result.**

We also recorded an empirical diagonal latent prior (31 means/sds) for a later
prior-refit experiment; it is not used in the direct-map numbers here.

---

## 2. Held-out results (n=40 round-19 cohort; model never saw it)

### 2.1 Width/depth: direct ridge vs neutral and per-subject fit

Direct-ridge median / P90 absolute error (cm) and fitted median relative %:

| held-out width/depth | direct median / P90 | direct median rel% |
| --- | ---: | ---: |
| chest breadth | 6.36 / 12.14 | 22.3 % |
| chest depth | 1.47 / 3.25 | 6.1 % |
| waist breadth | 1.43 / 3.18 | 4.6 % |
| waist depth | 2.26 / 3.63 | 11.3 % |
| hip breadth | 2.44 / 5.06 | 7.1 % |
| buttock depth | 1.09 / 3.49 | 4.8 % |

Top-line, same n=40 cohort:

| | neutral (before) | per-subject fit (round 19) | **direct ridge** |
| --- | ---: | ---: | ---: |
| mean per-field median, width/depth | 4.961 | 2.451 | **2.509** |
| mean per-field P90, width/depth | 11.681 | 4.301 | **5.124** |
| mean per-field median, 3 new circumferences | 2.891 | 2.083 | **1.904** |
| mean per-field P90, 3 new circumferences | 6.998 | 4.766 | **4.836** |

So the direct map retains **~98 % of the per-subject median reduction**
(4.961→2.509 vs →2.451) and ~89 % of the P90 reduction, without optimizing
to the individual's measures. New-circumference median is actually slightly
better than the per-subject fit; P90 about the same. It is not a pass — see §4.

### 2.2 New held-out circumferences (direct ridge, n=40)

| field | direct median / P90 (cm) | median rel% | per-subject after median (cm) |
| --- | ---: | ---: | ---: |
| wrist | 1.832 / 3.197 | 11.2 % | 1.824 |
| calf | 1.864 / 4.493 | 4.7 % | 2.013 |
| thigh | 2.017 / 6.817 | 3.7 % | 2.413 |

All three direct medians are close to or better than the per-subject results
(calf and thigh better; wrist essentially equal). No new circumference passes
the gate (best median: thigh 3.7 %; best P90: calf 12.8 %).

### 2.3 Independent n=20 held-out check (round-18 cohort)

The same trained weights applied to the 20 subjects from the earlier round-18
pilot (disjoint from n=40 and from the 40 training subjects):

| | neutral | per-subject fit (round 18) | **direct ridge** |
| --- | ---: | ---: | ---: |
| width/depth mean median (cm) | 4.652 | 2.491 | **2.456** |
| width/depth mean P90 (cm) | 12.491 | 4.123 | **4.811** |
| new-circ mean median (cm) | not measured | not measured | **1.980** |
| new-circ mean P90 (cm) | not measured | not measured | **4.128** |

The n=20 check is the same direction: direct ridge slightly beats per-subject
fit on the median (2.456 vs 2.491) and is worse on the tail (4.811 vs 4.123).
It is a genuine second validation of the learned mapping (new cohort), though
both cohorts had previously been used as evaluation sets for the per-subject
fits; the model's training labels came only from the round-16 training split.

### 2.4 Stature criterion

Direct ridge stature error: n=40 median **0.015 cm**, P90 **1.504 cm**;
n=20 median 0.013 cm, P90 0.403 cm. The A3 criterion is stature error ≤1 cm;
n=20 passes, **n=40 P90 fails**. Median is negligible.

---

## 3. What this adds vs per-subject fits

- Previous rounds needed an optimization per heldout subject (31 bounded
  variables, ~17 s per fit). This round shows a **6-input linear map learned
  from 40 other subjects** can predict the latent and reproduce essentially
  all of the held-out median improvement (n=40: 2.509 vs 2.451 cm; n=20: 2.456
  vs 2.491 cm) plus comparable/better new-circumference medians.
- It therefore gives a true cross-subject validation path: train on the
  round-16 training pool, evaluate on heldout; no per-subject labels are
  supplied at evaluation time beyond the 4 measurements that are model
  inputs.
- Limitations/caveats:
  - training targets are the *baseline per-subject latent solutions*, which are
    not unique (31 variables vs 4 targets, weak prior); the ridge map learns
    one solution field, not a ground-truth latent representation;
  - n_train=40 is small for a 31-output regression, with only 6 features
    (sex + 4 measures); no shoulder/arm-length input;
  - 4 latent coordinates never moved in the training solver (std 0), so the
    map trivially learns zero for them;
  - 17/1240 (n=40) and 6/620 (n=20) predicted coordinates were clipped to MHR
    bounds;
  - direct-ridge P90 is worse than per-subject fit (n=40 5.12 vs 4.30 cm;
    n=20 4.81 vs 4.12 cm); tail errors remain;
  - both heldout cohorts had already been used to evaluate per-subject fits in
    earlier rounds; they are untouched by round-20 training, but not a fresh
    data collection;
  - no prior-refit optimization was run from the learned mean (only the direct
    map); no learned prior has been validated as a fitting prior yet.

---

## 4. A3 gate status — still not passed

Using the direct-ridge n=40 result (and same definition caveats as rounds
18/19):

- width/depth: **no field has median relative ≤3 %** (best is waist breadth
  4.6 %); **no field has P90 ≤6 %** (best is waist breadth 11.7 %).
- new circumferences: calf has median 4.7 %, thigh 3.7 %, wrist 11.2 %; no
  field has P90 ≤6 % (calf 12.8 % is best). Only per-subject fit had one field
  (waist breadth 2.75 %) below the median threshold — the direct map does not.
- stature: n=40 P90 1.50 cm >1 cm.
- the protocol's 8-name heldout list is still not implemented; we have 3 new
  named circumference proxies (thigh, calf, wrist) plus width/depth. The
  biceps/forearm flexed, knee/elbow circumference, neck anchor and shoulder
  landmarks remain data/definition gaps (round 19 §4).
- chest breadth remains the worst width field (direct 6.36 cm median,
  essentially neutral 6.35; per-subject round-19 7.43), consistent with the
  compressed-at-maximum-inspiration definition caveat.

**Bottom line:** the direct ridge map is a real step from per-subject
optimization to a generalizable model: on two independent heldout cohorts it
matches the per-subject fit's median-level width/depth improvement. But it does
not meet the A3 relative/P90/stature thresholds, and the remaining definition
and 8-name gaps are unchanged.

---

## 5. Reproduce

Local-only prerequisites: `/tmp/ansur2` CSVs, `/tmp/mhr-common/rig.npz`,
`/tmp/mhr-lod1/lod1.npz`, SciPy 1.18.1 at `/tmp/mhr-probe-scipy`.

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_train_prior_fit.py --n-per-sex 20
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_learned_prior.py
cargo test --locked -q -p foreplay-persona --test ansur_ii_learned_prior_probe
```

The training fit took 856 s (40 fits); the learned-prior analysis (CV,
mapping, evaluations) took ~24 s. The training-latent `.npz` is write-only to
`/tmp`, never committed.

## 6. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_train_prior_fit.py` | fits the 40-subject round-16 training cohort latents |
| `scripts/probe_persona_ansur2_learned_prior.py` | ridge map, training CV, direct heldout n=40 + n=20 evaluation |
| `docs/persona/research/ansur-ii-train-prior-fits.json` | training-cohort aggregate receipt |
| `docs/persona/research/ansur-ii-learned-prior.json` | learned-model aggregate receipt |
| `docs/persona/research/ansur-ii-learned-prior.md` | this report |
| `crates/foreplay-persona/tests/ansur_ii_learned_prior_probe.rs` | pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
