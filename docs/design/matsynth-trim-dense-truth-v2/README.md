# MatSynth trim — dense truth v2: the normal-averaging truth, and a continuous-limit POM truth

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Wave C / [G7](../continuum-tessera-closure-board.md) follow-up
**State:** executed owned **T1** micro-readout addendum on one region. v1 evidence is
unchanged. **Not** T3 dense geometry, not a renderer proof, not AAA.

**Files**

| File | Content |
|---|---|
| [`dense_truth_report_v2.json`](dense_truth_report_v2.json) | all v2 numbers, definitions, gates, hashes, commands |
| [`scripts/matsynth_trim_dense_truth_v2.py`](../../../scripts/matsynth_trim_dense_truth_v2.py) | the deterministic script that produced this report (new file) |
| [v1 README](../matsynth-trim-dense-truth-v1/README.md) · [v1 report](../matsynth-trim-dense-truth-v1/dense_truth_report.json) · [v1 script](../../../scripts/matsynth_trim_dense_truth.py) | unchanged evidence; v1 README only gains a pointer to this page |
| [external reference review](../matsynth-trim-external-reference-review.md) §4.3/§5 | the T1 protocol and the gates this is measured against |

**Command (already run, from the repo root)**

```sh
python3.14 scripts/matsynth_trim_dense_truth_v2.py \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-dense-truth-v2 \
  --region trim_mid_medieval_blocks_05
```

`python3.14` = numpy 2.4.6, Pillow 12.3.0. The v2 run took ~4.2 min
(≈94 s layer marches + ≈158 s continuous-limit solve); timings vary by host.

## 0. Answer in one screen

1. **v1's normal truth was the uv-uniform mean of unit normals.** With that
   convention the height-regenerated (`h-regen`) normal still fails p95:
   **6.770° > 6°**; v1 reproduces to `max_abs_delta = 0.0`.
2. **That is one convention, not the only defensible truth.** The
   **surface-area-weighted mean normal** `normalize(Σ aᵢ nᵢ)`,
   `aᵢ = sqrt(1+|∇hᵢ|²)`, is the shading-equivalent mean orientation of the
   displaced surface (`∫ n dA = ∫ (−∇h, 1) du dv`). Under this truth the
   height-regenerated normal is **1.012° mean / 4.662° p95 → PASS** (mean ≤2°,
   p95 ≤6°); authored `normal_gl` is 0.733°/3.254° and fd-from-H0 is
   0.681°/3.238° — both pass too. The `h-regen` **p95 gate flips fail → pass**
   if this corrected criterion is adopted.
3. **The third definition — the normal of the mean height — is the h-regen
   estimator itself**: h-regen is 0° against it *by construction* (a tautology,
   not independent evidence). Authored normal is 0.530°/2.277° against it.
4. **So v1's statement "height-regenerated normal fails the normal gate" is
   truth-convention-dependent, not an unconditional gate failure.** The wording
   "area-mean truth" in v1 was misleading: it averaged the 4×4 dense samples
   with equal weight in UV space, it was not weighted by surface area.
5. **No real gate closes.** The completion-report §6.5 *relief vs dense truth*
   gate is defined against **T3** (displaced mesh / ray-traced implicit depth,
   ≥4× supersampling) and remains **NOT_MEASURED**. All v1/v2 numbers are T1
   prefilter self-consistency.
6. **POM:** 24-vs-1024 compares two finite-layer implementations, not dense
   truth. Against the **continuous-limit (infinite-layer) truth of the same
   UV-shift model**, 24-layer verdicts are unchanged: p95 **pass** 0.8069 mm,
   RMS **fail** 2.768% PTV, max **fail** 82.02% PTV. But even 1024 and 2048
   layers miss one narrow crossing at pixel (406, 362) → **3.74 mm**, so v1's
   "1024 layers meets all three gates" holds only *against the 2048-layer
   reference*, not against the model limit. T3 is still NOT_MEASURED.

## 1. Normal filtering: mean-of-normals vs area-weighted mean normal vs normal-of-mean-height

Let `nᵢ` be the dense unit normal of dense texel `i` inside a level-0 texel's
4×4 footprint, and `aᵢ = sqrt(1 + |∇_d hᵢ|²)` the dense surface-area element per
unit UV area.

| Truth operator | Definition | What it answers |
|---|---|---|
| **uv-uniform mean of unit normals** (`v1`) | `normalize(Σ nᵢ)` | mean normal direction when every dense texel has equal UV weight; natural target of an ideal vector-downsampled normal mip / a screen-space-averaged supersampled normal buffer |
| **surface-area-weighted mean normal** | `normalize(Σ aᵢ nᵢ)` | mean orientation of the displaced surface; shading-equivalent for Lambertian irradiance because `∫(n·l) dA = (∫n dA)·l` and `n dA = (−∇h, 1) du dv` |
| **normal of the mean height** | `FD(area-mean dense height)` with the level-0 central-difference stencil | the normal of the box-filtered height field — exactly what the height-mip pipeline produces (h-regen); a reference *definition*, not an independent truth |

Two useful identities/checks (measured):

* `normalize(Σ aᵢ nᵢ)` equals the **normal of the mean gradient**
  `normalize([−mean(∂ₓh), −mean(∂_y h), 1])` to **1.7e-6° max** — the
  algebraic identity holds.
* That area-weighted truth is **not** the discrete `FD(area-mean height)`:
  they differ by **1.012° mean / 4.662° p95** (max 28.68°). The level-0 central
  difference of 4×4 block means does not commute exactly with the box average
  (it spans two neighbouring blocks' means, not the footprint boundary).
* The v1 truth and the area-weighted truth differ by mean 0.313°, p95 1.964°,
  max 23.13° — small for most pixels, large in the tail.
* area weights on this relief: mean 1.2165, median 1.0063, p95 2.9546, max
  28.54 (so the weighting is not a no-op).
* flat-normal negative control fails both gates under every truth
  (mean 12.8–13.1°, p95 68.0–69.1°, max ~81°): the harness discriminates.

### 1.1 Angle matrix, degrees — mean / p95 (max)

Border 3 texels dropped → **288,036** pixels. Count stored in the JSON.

| candidate normal | vs uv-uniform mean of normals (v1 truth) | vs surface-area-weighted mean normal | vs normal-of-mean-height |
|---|---:|---:|---:|
| authored `normal_gl` | 0.912 / 5.032 (20.27) | **0.733 / 3.254** (17.84) | 0.530 / 2.277 (17.30) |
| finite difference from H0 | 0.860 / 5.034 (20.09) | 0.681 / 3.238 (17.78) | 0.457 / 2.264 (17.29) |
| normal from prefiltered (box-filtered) height | 1.190 / **6.770** (28.75) | **1.012 / 4.662** (28.68) | 0 / 0 (identity) |

Gate thresholds are unchanged from v1/§6.5: **mean ≤ 2°, p95 ≤ 6°**.

| candidate | vs v1 truth | vs area-weighted truth | vs normal-of-mean-height |
|---|---|---|---|
| authored `normal_gl` | PASS / PASS | PASS / PASS | PASS / PASS |
| finite difference from H0 | PASS / PASS | PASS / PASS | PASS / PASS |
| normal from prefiltered height | PASS mean / **FAIL p95** | **PASS / PASS** | identity (tautology) |

**The one changed T1 micro-gate verdict:** `prefilter.normal.height_regen.p95`
is **fail (6.770°)** under the v1 UV-uniform truth and **pass (4.662°)** under
the surface-area-weighted truth. `prefilter.normal.height_regen.mean`
(1.190° → 1.012°) stays pass. Nothing else flips.

Height round-trip, H0 vs area-mean dense height, is reproduced exactly and is
unchanged: RMS **0.05346 mm = 0.262% PTV** (≤1% PASS); max **0.8042 mm =
3.948% PTV** (≤5% PASS).

### 1.2 Which criterion is "the truth"?

Both are real averages of the same dense field; they answer different
questions and the §6.5 wording (*"normal mean ≤2°, p95 ≤6°"* against *"dense
truth (ray-traced/implicit depth or displaced mesh)"*) does not name the
averaging measure.

* If the reference is **a supersampled normal buffer averaged down to the
  candidate footprint**, the v1 UV-uniform mean of unit normals is the natural
  operator — and h-regen fails p95 at 6.770°.
* If the reference is **the mean orientation of the filtered displaced
  surface** (what a Lambertian pixel integrates), the surface-area-weighted
  mean normal is the correct operator — and h-regen passes (1.012° / 4.662°).
* The normal-of-mean-height definition is **the height-mip pipeline's own
  estimator**; testing h-regen against it is a self-consistency identity, not a
  gate.

**Recommendation (for the next gate text):** name the operator explicitly, e.g.
"candidate normal vs the surface-area-weighted mean normal of the dense height
field `normalize(Σ aᵢ nᵢ)`; report the uv-uniform mean-of-normals as a
secondary diagnostic". Until that is decided, report both rows and do not claim
h-regen "passes the dense-truth normal gate": under the v1 operator it still
fails p95, and neither operator is a **T3** render/geometry truth.

**Honest correction to v1:** v1 called this "the area-mean dense truth" and
read `6.770°` as a failed filter. The measurement is right; the interpretation
was reading one averaging convention as if it were the definition. The
physically motivated surface-area-weighted mean normal is a better default
criterion, and it changes that one verdict to pass — but this is a T1
prefilter convention decision, not evidence that the material or renderer now
matches dense geometry.

## 2. POM: layer convergence is not dense truth; use the continuous limit of the model

v1 used the same UV-shift parallax model at **2048 layers** as "truth" and
checked 1024-vs-2048 (p95 0.00995 mm, max 0.01347 mm). That is **implementation
convergence of a finite-layer scheme**, not the dense limit of the model.

v2 adds the **continuous-limit (infinite-layer) solve** of the same model: the
first root `t ∈ [0,1]` of

```
g(t) = h_norm(u − t·sx, v − t·sy) − t
```

found by a 4096-step depth-grid bracket (first non-positive sample) and 48
bisection iterations, with the same bilinear / clamp-at-edge sampling as
`parallax_sample` and `pom_march`.

Sanity: 0 pixels without a non-positive crossing; 0 pixels where the 2048-layer
answer is earlier than the continuous root by more than one 2048-layer step
(max early diff 0.009946 mm = one 2048 step 0.009946 mm); at the outlier pixel
an independent 200,000-sample scan gives the same first crossing (t=0.31606).
The solver definition and parameters are in the JSON
(`pom_depth_truth_experiment.continuous_solver`).

### 2.1 Depth error vs continuous-limit truth (294,912 pixels, PTV 20.3699 mm)

| layers | p95 mm | RMS mm (% PTV) | max mm (% PTV) | px >1 mm | layer-cap hits | gates p95 / RMS / max |
|---:|---:|---:|---:|---:|---:|---|
| **24** | **0.8069** | 0.5639 (**2.768%**) | 16.708 (**82.02%**) | 192 (0.0651%) | 1,067 | **pass / fail / fail** |
| 1024 | 0.01888 | 0.01331 (0.0653%) | 3.7461 (18.39%) | 1 (0.000339%) | 0 | pass / pass / **fail** |
| 2048 | 0.009449 | 0.008936 (0.04387%) | 3.7361 (18.34%) | 1 (0.000339%) | 0 | pass / pass / **fail** |

For comparison, the v1 24-vs-2048 numbers are reproduced exactly (p95 0.80576,
RMS 0.56390 mm / 2.768% PTV, max 16.717 mm / 82.07% PTV, 191 px >1 mm). The
24-layer **gate verdicts are identical** against the continuous limit
(p95 pass; RMS fail; max fail) — the conclusion for 24 layers does not depend
on which of the two references is used.

### 2.2 The missed crossing (why 1024/2048 are not truth either)

| | value at pixel (x=406, y=362) |
|---|---:|
| continuous-limit depth fraction | **0.316060** |
| 24-layer depth fraction | 0.459812 |
| 1024-layer depth fraction | 0.499961 |
| 2048-layer depth fraction | 0.499473 |
| abs error 2048 vs continuous | **3.736 mm (18.34% PTV)** |
| abs error 1024 vs continuous | 3.746 mm |
| abs error 24 vs continuous | 2.928 mm |

`g(t)` dips negative in a narrow interval around t≈0.31606 and the 1024/2048
layer grids step over it, stopping at the later crossing near 0.4995. Only
this one pixel is >0.02 mm away from the continuous root for 2048. This is a
real missed-feature failure of the discretisation, not numerical noise (it
persists at a 200k-sample scan). Therefore:

* "1024 layers meets all three gates" (v1, against the 2048 reference) becomes
  **fail on max** against the continuous limit.
* no finite layer count tested here is the model limit; the continuous-limit
  solve is the right reference for layer-convergence questions.
* but the continuous limit is **still the UV-shift model** (fixed
  `max_uv_shift = 0.035`; no silhouette, no self-shadow, no physically
  parameterised POM, no displaced-mesh ray trace). It is **not T3** and does
  not close the §6.5 relief gate.

## 3. Gate status — what changed and what did not

| gate | v1 | v2 | change |
|---|---|---|---|
| normal authored mean / p95 vs v1 truth | pass / pass | pass / pass | none |
| normal h-regen mean / p95 vs v1 truth | pass / **fail** | pass / **fail** | none (reproduced) |
| normal h-regen p95 vs **surface-area-weighted** truth | not measured | **pass** (4.662°) | **the one flip** |
| normal authored p95 vs area-weighted truth | not measured | pass (3.254°) | new row |
| normal h-regen vs normal-of-mean-height truth | not measured | identity (0°) | tautology, not a gate |
| height round-trip RMS / max | pass / pass | pass / pass | none |
| pom24 vs layer truth: p95 / RMS / max | pass / fail / fail | pass / fail / fail | none (v1 used 2048; v2 uses continuous) |
| 1024 reference vs 2048 / continuous | pass / pass / pass (v1, vs 2048) | **pass / pass / fail** (vs continuous) | **new observation: 1 px max failure** |
| §6.5 relief vs dense truth (**T3**) | NOT_MEASURED | NOT_MEASURED | none |

**Answer to "does any gate status change?"** Yes, exactly one T1 micro-gate
verdict is criterion-dependent: `prefilter.normal.height_regen.p95` flips
**fail → pass** if the surface-area-weighted mean normal is adopted as the
normal truth (4.662° < 6°). Under the original v1 uv-uniform truth it stays
fail, and the 24-layer POM verdicts are unchanged. The actual completion-report
§6.5 **T3** gate is still **NOT_MEASURED**; no T3 gate changed.

## 4. Limits (honest)

* One region, one owned procedural fixture, **T1 only** — interpolation of the
  same 16-bit height samples (4× Catmull-Rom, a=−0.5, edge clamp). Not
  independent ground truth, not realism, not AAA.
* No T3 dense geometry; no silhouette, AO, GI/shadow, POM self-shadow,
  performance, temporal, second verifier or external matched peer.
* The area-weighted truth uses the same dense finite-difference gradients as
  the dense normals; a different kernel/slope operator would shift the small
  residuals. The 1.012°/4.662° residual between h-regen and the area-weighted
  truth is the discretisation difference between `FD(mean h)` and
  `mean(FD h)`, not noise.
* The continuous-limit POM truth is the exact limit of **the same UV-shift
  model**, not a physically parameterised POM: `max_uv_shift`, clamp sampling,
  single height field, no silhouettes. The 4096-step bracket could in principle
  miss a sub-grid feature; it found the one at pixel (406, 362), validated by a
  200k scan, and no pixel has a 2048 answer earlier than the continuous root
  by more than one step.
* `layer_cap_hits` counts pixels that *used* the last layer (steps == layers);
  it is not by itself a failure count.
* v1's evidence JSON is byte-identical (hash below). v1's README gained a
  pointer to this page only.

## 5. Hashes

| artifact | SHA-256 |
|---|---|
| `scripts/matsynth_trim_dense_truth_v2.py` | `13d5a30c8f469c8172f9a2309d3f413487c276ac42521208838c99c5dcab95c9` |
| `docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json` | `55dec7517c82cc8859b1ece6ea5ea8e47932739725f9c7a217da2dffb743fbcc` |
| `scripts/matsynth_trim_dense_truth.py` (unchanged) | `53d9dd26899c8dd0c53e0e0d8f6883a18a39bfd1cc51cb92ba9c4a8ec14d756d` |
| `docs/design/matsynth-trim-dense-truth-v1/dense_truth_report.json` (unchanged) | `a607a2d8484935691615a7209467eaf6d9aef1878ad1a11bd68898d9711bc0cb` |

Input hashes (unchanged from v1): `height16.png` `43c2ad8f…`, `normal_gl.png`
`e34a53b6…`, manifest `ca0750ec…`, spec `77ec8fbd…` — full values in the JSON
`inputs.sha256`. `relationship_to_v1.reproduction_checks` reports
`max_abs_delta_vs_v1_report = 0.0` and `all_reproduced_within_1e-9 = true`.
