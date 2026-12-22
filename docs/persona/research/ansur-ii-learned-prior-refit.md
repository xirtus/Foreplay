# ANSUR II → MHR learned-prior refit (round 21)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Continues:** [ansur-ii-learned-prior.md](ansur-ii-learned-prior.md) (round 20) ·
[ansur-ii-subject-fit-extended.md](ansur-ii-subject-fit-extended.md) (round 19) ·
A3 in [anatomy-research.md](anatomy-research.md)

**Status: learned-prior refit implemented and run on the n=40 heldout cohort.
It fixes the direct map's stature failure and improves its P90 tail, but only
matches the per-subject baseline — A3 still fails.** 40/40 converged after a
baseline-start fallback for 4 subjects that stalled from ridge initialization.
After refit: width/depth mean median **2.482 cm** (P90 **4.270**), new-circ
mean median **2.076** (P90 **4.387**), stature P90 **0.001 cm**. Compare
round-20 direct ridge 2.509 / 5.124 and per-subject baseline 2.451 / 4.301.
Only waist breadth has median relative ≤3 %; no field has P90 ≤6 %.

**Artifacts**

- Refit solver: [`scripts/probe_persona_ansur2_learned_prior_refit.py`](../../../scripts/probe_persona_ansur2_learned_prior_refit.py)
- Final receipt (w=0.01, fallback): [ansur-ii-learned-prior-refit.json](ansur-ii-learned-prior-refit.json)
- Preliminary w=0.05 receipt: [ansur-ii-learned-prior-refit-w005.json](ansur-ii-learned-prior-refit-w005.json)
- 8-name feasibility: [ansur-ii-eight-measure-feasibility.md](ansur-ii-eight-measure-feasibility.md)
- Pin tests: [`crates/foreplay-persona/tests/ansur_ii_learned_prior_refit_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_learned_prior_refit_probe.rs)

No runtime changes. Aggregate receipts only; training latents remain `/tmp`.

---

## 1. Refit objective

From round 20: 40 training-split subjects (20M/20F) were each fitted with the
31-variable solver, giving latent vectors x_train; ridge map W (6 inputs:
intercept, sex, standardized stature/chest/waist/hip → 31 latents, λ=0.1)
gives conditional mean `mu(z) = W z`.

For a heldout subject, refit with the learned conditional Gaussian prior:

```
minimize ||measure(x) - target||^2
       + weight^2 * sum_j ((x_j - mu_j(z)) / sigma_j)^2
```

- `sigma_j` = standard deviation of the training residuals `x_train - mu(z_train)`
  per coordinate (median 0.0386, range 0–0.440), floored at 0.02 for four
  near-zero axes.
- Bounds = official MHR limits (identity ±3), 31 free variables.
- Initialization = clipped ridge prediction `mu(z)`; scipy least_squares trf,
  x_scale=jac, diff_step=1e-5, max_nfev=60.
- **Weight 0.01 final** (a priori scale, not CV-selected). Preliminary weight
  0.05 is preserved in its own receipt.

## 2. Convergence and weight

- From the ridge initialization at weight **0.05**: 36/40 fits reached max
  residual ≤0.5 cm; the same four subjects were stuck (max residual up to
  6.154 cm) → metrics 2.561 / 4.975 (width/depth), new 2.213, stature P90
  0.598. That receipt is preserved but not used as final.
- At weight **0.01** from the ridge initialization: still the same 4/40
  stalled (max 3.383 cm). **Fallback:** for those 4 subjects only, run the
  standard round-18/19 baseline fit first, take its latent as the
  initialization, then rerun the learned-prior objective.
- Final w=0.01 / fallback: **40/40 converged**, max training residual median 0,
  P90 0.001, max **0.012 cm**; 4 fallbacks; 440.6 s; nfev max 60.
- The weight was chosen after a small sweep, not via formal CV; this is a
  shakedown of the prior, not a tuned model.

## 3. n=40 heldout result (round-19 cohort)

Mean-of-field summary (cm):

| | neutral | per-subject baseline (round 19) | direct ridge (round 20) | **learned-prior refit** |
| --- | ---: | ---: | ---: | ---: |
| width/depth mean median | 4.961 | 2.451 | 2.509 | **2.482** |
| width/depth mean P90 | 11.681 | 4.301 | 5.124 | **4.270** |
| new-circ mean median | 2.891 | 2.083 | 1.904 | **2.076** |
| new-circ mean P90 | 6.998 | 4.766 | 4.836 | **4.387** |
| stature median / P90 | — | 0 / 0 | 0.015 / 1.504 | **0 / 0.001** |

Per-field median/P90 after refit (cm):

| field | median | P90 | median rel% |
| --- | ---: | ---: | ---: |
| chest breadth | 7.671 | 9.362 | 25.6 % |
| chest depth | 1.536 | 2.569 | 6.1 % |
| waist breadth | 0.765 | 2.771 | 2.5 % |
| waist depth | 1.788 | 3.361 | 7.7 % |
| hip breadth | 2.121 | 4.170 | 5.9 % |
| buttock depth | 1.011 | 3.384 | 4.3 % |
| wrist | 1.827 | 3.200 | 11.2 % |
| calf | 1.716 | 3.815 | 4.6 % |
| thigh | 2.686 | 6.147 | 4.6 % |

**Interpretation.** The learned-prior refit is essentially the same as the
per-subject baseline on width/depth median (2.482 vs 2.451, 1.3 % worse) and
slightly better on P90 (4.270 vs 4.301). It improves materially over the
round-20 direct ridge on P90 (5.124→4.270) and fixes the stature criterion
(P90 1.504→0.001), but loses some of the direct ridge's new-circumference
median advantage (1.904→2.076). So the prior refit **matches but does not
surpass** the baseline. A3 is still not passed:

- only waist breadth median relative is ≤3 % (2.5 %);
- no field has P90 ≤6 % (lowest is thigh 9.0 %);
- the eight-name gate is still not measurable (see feasibility report).

## 4. Extra input-measure screen (negative, not adopted)

Using the same training latents we also screened ridge models with A3-style
extra inputs: shoulder breadth (`biacromialbreadth`, `bideltoidbreadth`) and
arm length (`acromionradialelength`, `radialestylionlength`). Training CV
improved slightly (e.g. base 2.389 → all-six 2.207) but n=40 heldout
width/depth did not improve: base 2.509 / 5.124; best median variant
(biacromial+uparm) 2.507 / 5.164; best P90 variant (bideltoid+uparm)
2.546 / 4.651; all-six 2.574 / 8.486. No heldout gain was adopted.
(Quick exploratory screen, not part of the accepted receipt.)

## 5. What would be needed to pass A3

- Even on the three implemented heldout proxies (thigh, calf, wrist) after
  refit: median relative 4.6 / 4.6 / 11.2 %, P90 9.0 / 10.6 / 21.4 % — all
  above the gate.
- Only 3 of the 8 named heldout measures have a proxy operator; the other 5
  are blocked by ANSUR definitions/pose and MHR landmarks. Details and exact
  missing pieces: [ansur-ii-eight-measure-feasibility.md](ansur-ii-eight-measure-feasibility.md).
- Current data can not pass A3 as specified: the required 8-name heldout set
  is not measurable, and the achievable proxies fail the thresholds.
- Better results may need (a) the missing operators (flexed-pose biceps/forearm,
  knee/elbow circumference source, neck height anchor, shoulder surface
  landmarks), (b) new inputs such as shoulder/limb length if a matching
  operator exists, (c) more training subjects or a richer latent basis.

## 6. Reproduce

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_learned_prior_refit.py --n-per-sex 20 --weight 0.01
cargo test --locked -q -p foreplay-persona --test ansur_ii_learned_prior_refit_probe
```

Final run took 441 s (40 fits). Weight 0.05 preliminary is the same script with
`--weight 0.05` before the fallback (receipt preserved).

## 7. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_learned_prior_refit.py` | learned-prior refit solver + run |
| `docs/persona/research/ansur-ii-learned-prior-refit.json` | final w=0.01/fallback receipt |
| `docs/persona/research/ansur-ii-learned-prior-refit-w005.json` | preliminary w=0.05 receipt |
| `docs/persona/research/ansur-ii-learned-prior-refit.md` | this report |
| `docs/persona/research/ansur-ii-eight-measure-feasibility.md` | 8-name gate feasibility report |
| `crates/foreplay-persona/tests/ansur_ii_learned_prior_refit_probe.rs` | pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
