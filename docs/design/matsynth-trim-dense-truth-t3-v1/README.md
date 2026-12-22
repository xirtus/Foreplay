# MatSynth trim — dense truth T3 v1: own displaced-relief silhouette + depth truth

**Date:** 2026-12-21  
**Mode:** ENGINE R&D, Wave E / [G7b](../continuum-tessera-closure-board.md)  
**State:** executed **T3** own-asset readout — one region, two orthographic cameras.
**Not** an AAA comparison, not a complete plan-gate closure, not a renderer proof.

**Files**

| File | Content |
|---|---|
| [`dense_truth_t3_report_v1.json`](dense_truth_t3_report_v1.json) | every number, threshold, definition, hash, command, gate verdict |
| [`scripts/matsynth_trim_dense_truth_t3.py`](../../../scripts/matsynth_trim_dense_truth_t3.py) | new deterministic script (numpy + Pillow only, CPU, no scipy) |
| [`truth_shaded_view_35deg.png`](truth_shaded_view_35deg.png) · [`truth_shaded_view_60deg.png`](truth_shaded_view_60deg.png) | T3 truth images: fixture albedo × N·L at 4× supersampling |
| [`truth_depth_view_35deg.png`](truth_depth_view_35deg.png) · [`truth_depth_view_60deg.png`](truth_depth_view_60deg.png) | 16-bit truth depth, value = z / 21.2701 mm × 65535, 0 = background |
| [`truth_mask_view_35deg.png`](truth_mask_view_35deg.png) · [`truth_mask_view_60deg.png`](truth_mask_view_60deg.png) | truth silhouette masks |
| [`silhouette_diff_view_35deg_flat.png`](silhouette_diff_view_35deg_flat.png) · [`silhouette_diff_view_60deg_flat.png`](silhouette_diff_view_60deg_flat.png) | grey both, **red truth-only**, blue candidate-only, black background |
| [`silhouette_diff_view_35deg_grid_1tex.png`](silhouette_diff_view_35deg_grid_1tex.png) · [`silhouette_diff_view_60deg_grid_1tex.png`](silhouette_diff_view_60deg_grid_1tex.png) | same colours, sampled 1-texel displaced grid |
| [`depth_error_view_35deg_flat.png`](depth_error_view_35deg_flat.png) · [`depth_error_view_60deg_flat.png`](depth_error_view_60deg_flat.png) | \|Δz\| heat ramp 0–5 mm over common coverage (black = outside) |
| [`depth_error_view_35deg_grid_1tex.png`](depth_error_view_35deg_grid_1tex.png) · [`depth_error_view_60deg_grid_1tex.png`](depth_error_view_60deg_grid_1tex.png) | same for the 1-texel grid |
| [`t3_overview.png`](t3_overview.png) | contact sheet: truth image, silhouette diff flat/1tex, depth error flat/1tex, both views |
| [v1 T1 README](../matsynth-trim-dense-truth-v1/README.md) · [v2 T1 README](../matsynth-trim-dense-truth-v2/README.md) | the earlier **T1** readouts (unchanged; different truth class) |
| [external reference review](../matsynth-trim-external-reference-review.md) §4.3 | truth classes, metrics, thresholds quoted below |

**Command (already run, from the repo root)**

```sh
python3.14 scripts/matsynth_trim_dense_truth_t3.py \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-dense-truth-t3-v1 \
  --region trim_mid_medieval_blocks_05
```

`python3.14` = 3.14.6, numpy 2.4.6, Pillow 12.3.0, macOS arm64. The run took 57–140 s on this host (timing only); the deterministic numbers were
identical across reruns. Default `--px-per-m 768 --supersample 4 --views 35,60`.
No other dependency, no GPU, no renderer change.

![T3 overview](t3_overview.png)

## 0. Answer in one screen

1. **A T3 artifact exists.** A real displaced solid is built from the region's
   metric height: top `z = dense(x,y) − min(dense)` over the 1.0 × 0.5 m rectangle,
   solid `0 ≤ z ≤ top`; rendered by ray–height intersection (not POM) at two
   orthographic cameras, **35° and 60° from the normal, 768 px/m, 4× supersampling**.
2. **Label.** The *rendering* is T3 (displaced solid + ray–height intersection).
   The height it displaces is the **T1** 4× Catmull-Rom upsample of H0 (a = −0.5,
   edge clamp), so the surface still inherits T1's interpolation ambiguity.
   **T2** (resolution-invariant surface) does not exist for MatSynth `grow(n)`;
   **T4** (AAA) is absent. This is our own procedural fixture, not AAA.
3. **Authored flat geometry fails the silhouette gate at both views.** 35°:
   boundary p95 **8.0 px**, XOR **5,130 px** (2.08% of truth area), IoU 0.979235;
   60°: p95 **13.0 px**, XOR **8,412 px** (5.40%), IoU 0.946031. All differences
   are truth-only pixels: the real relief adds a silhouette band that a flat quad
   cannot have (2.27% / 5.71% of the base-projected area).
4. **Sampled displaced grids meet the silhouette gate.** At 8-texel grid spacing
   (10.42 mm vertices) p95 is **1.0 px** at both views, mismatch 0.089% / 0.262%;
   at 4-texel 0.0 / 1.0 px, 0.031% / 0.092%; at 2-texel and finer p95 **0.0 px** and
   mismatch ≤ 0.033%. Gate: p95 ≤ 1 px **and** XOR area ≤ 0.5% of truth mask area.
5. **The rest of the plan gate is NOT fully closed.** On the strict population
   ("all commonly covered pixels") the depth max ≤ 5% PTV gate **fails for every
   sampled grid** — thin occlusion-fold / silhouette-edge pixels flip branch and
   give max 3.71 mm (18.2% PTV) for the finest 0.5-texel grid, although its depth
   p95 is 0.038 mm and RMS 0.346% PTV. If the protocol's "drop a stated border"
   allowance is applied — drop pixels within 1 output px of either silhouette
   boundary or of a truth depth jump > 1 mm — then `grid_2tex`, `grid_1tex` and
   `grid_half_tex` **pass all three depth gates at both views**. Of these only
   `grid_half_tex` also passes the height gates (RMS 0.170% PTV, max 2.80% PTV).
6. **Controls fail as required.** A constant-mean-height block and a V-flipped
   height field both fail silhouette and depth gates. Solver checks: kink-profile
   refinement changes nothing (0 mask pixels, 0.0 mm); an independent z-scan ray
   marcher on 400 rays/view agrees to **9.3e-7 mm** with 0 mask disagreements.
7. **AO is NOT_MEASURED.** No T3 AO reference was built (closure-board says "AO if
   feasible"); normal-angle vs T3, GI/shadow, temporal, performance, second
   verifier, external AAA/T4 are also not measured.

## 1. What was built (T3, not T1, not T2)

* Region `trim_mid_medieval_blocks_05`, 768×384 px, 1.0×0.5 m, 768 px/m
  (1.30208 mm/texel), seed 128034743844866, recipe `medieval_blocks_05`.
  Decode `height_m = min_m + u16/65535 × range_m`; **H0 PTV = 20.3699 mm**.
* `dense` = separable 4× Catmull-Rom upsample of H0 (a = −0.5, edge clamp) —
  the same dense T1 field as v1. 3072×1536 samples, 0.3255 mm spacing.
  `z_dense = dense − min(dense)`: the datum is the dense minimum, so
  `max(z_dense) = 21.2701 mm` (Catmull-Rom undershoots 0.9008 mm below H0 min).
  Every % gate below uses the plan's **H0 PTV (20.3699 mm)**, not the larger
  dense range (so the gate is slightly conservative).
* Geometry: the top is the **piecewise-bilinear interpolant of the 4× dense
  samples**, solid `z ∈ [0, H(x,y)]` over `x∈[0,1], y∈[0,0.5]`. This gives
  implicit vertical side walls where the datum slices the solid; the silhouette
  is the union of the top projection and those walls.
* **Camera (both views):** orthographic; polar angle θ = 35° or 60° from +Z
  (surface normal); azimuth 90°, i.e. the tilt direction is +V / world +Y.
  Image x = world X, image **y_down = −Y cosθ + z sinθ**. Output scale
  **768 px/m**, **4× supersampling** (3072 px/m). Output images:
  800×356 px (35°) and 800×239 px (60°), 16 px margin.
  At max geometry height the silhouette shift is 12.20 px (θ 35°) and 18.42 px
  (60°). Output mask = 4×4 supersample coverage ≥ 0.5.
* **Renderer (CPU, numpy):** per image column the height field is a 1-D profile
  in `s = −Y cosθ`. It is piecewise linear with kinks at the dense sample row
  centres (and at candidate grid rows), so those kink positions are sampled
  **exactly**; no z stepping. With `g(s) = s + sinθ·h(s)`, the first hit from the
  camera at image row y is the smallest `s` with `g(s) ≥ y` (running prefix
  max + search), and `z = (y − s)/sinθ`. Because it samples the kinks, the
  method is exact for the chosen piecewise-bilinear geometry (no missed peaks).
* **Depth** = vertical height z above the datum at the first surface hit
  (metres; view-ray length = z / cosθ). Output-pixel depth = mean over covered
  supersamples. The pixel-level depth error is `|z_candidate − z_truth|`.
* **Candidates** (all with the same geometry/camera/4× SS):
  * `flat` — **authored** level-0 trim face, zero relief (the flat quad used by
    the normal-mapped mesh proofs);
  * `grid_8tex`, `grid_4tex`, `grid_2tex`, `grid_1tex`, `grid_half_tex` —
    **sampled** displaced geometry on a regular vertex grid with vertex spacing
    8, 4, 2, 1, 0.5 texels (10.42, 5.21, 2.60, 1.30, 0.651 mm; i.e. 96×48 …
    1536×768 cells over the rectangle), vertex heights sampled from the dense
    T1 field, **bilinear** reconstruction. (No triangle-diagonal variant was
    rendered; "sampled geometry" here means bilinear vertex grid, not a
    triangulated mesh.)
  * `control_constant_mean` — negative control: constant height at the dense
    mean; `control_v_flipped` — negative control: dense height sampled V-flipped.
* **Silhouette metric:** boundary = mask XOR 4-neighbour erosion (8-connected
  boundary). Distances are exact Euclidean between boundary pixel centres, both
  directions pooled into one symmetric distribution; p95 is over that pooled
  distribution. `mismatch` = XOR pixels / truth mask pixels (our reading of
  "mismatch ≤ 0.5% area at 0.5 m"; the JSON states this). "Changed silhouette
  pixels" = XOR count, split into truth-only (candidate misses) and
  candidate-only (extra).
* **Zero holes**: candidate-mask pixels with non-finite depth (0 for every
  candidate). Truth pixels a candidate does not cover are reported as
  truth-only silhouette mismatch and are not additionally required to be zero.
* **Thresholds** (quoted from the review §4.3 / completion report 6.5):
  silhouette p95 ≤ 1 px; mismatch ≤ 0.5% of truth area; depth p95 ≤ 1 mm;
  depth RMS ≤ 1% PTV; depth max ≤ 5% PTV; height RMS ≤ 1% PTV; height max
  ≤ 5% PTV; zero depth holes. POM silhouette is **NOT_MEASURED by policy** —
  the previous POM results are layered UV-shift readouts against a limit of the
  same model, not a T3 silhouette test, and POM is not a silhouette-capable
  path.

### Truth validation (in the JSON under each view)

| check | 35° | 60° |
|---|---:|---:|
| kink-profile refinement (subdivide 1→2): mask diff / max depth diff | 0 px / 0.0 mm | 0 px / 0.0 mm |
| independent z-scan (512 steps + 40 bisections, 400 random covered rays) max \|Δz\| | 9.30e-7 mm | 9.22e-7 mm |
| same check: mask disagreements inside / outside | 0 / 0 | 0 / 0 |
| truth mask pixels / zero-coverage truth pixels | 247,050 / 0 | 155,868 / 0 |

The independent check marches z from the top (`Y=(z sinθ − y)/cosθ`), finds the
first `h ≥ z` bracketing level and bisects the boundary; it shares no code path
with the column sweep.

## 2. Measured results

### 2.1 What the relief adds to the silhouette

| view | image | truth mask px | base projection m² | truth area m² | relief-added area m² | added / base | height shift at max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 35° | 800×356 | 247,050 | 0.409576 | 0.418854 | 0.009278 | 2.265% | 12.20 px |
| 60° | 800×239 | 155,868 | 0.250000 | 0.264262 | 0.014262 | 5.705% | 18.42 px |

Truth depth: mean 14.80 mm / p95 19.72 mm / max 21.26 mm at 35°;
mean 15.01 / p95 19.70 / max 21.22 mm at 60°.

### 2.2 Silhouette boundary error vs the T3 truth (both views; all candidates)

| candidate | p95 pooled px (35° / 60°) | mismatch % of truth area | XOR pixels | truth-only | candidate-only | IoU | silhouette gate |
|---|---:|---:|---:|---:|---:|---:|---|
| **flat** (authored) | **8.0 / 13.0** | **2.077% / 5.397%** | 5,130 / 8,412 | 5,130 / 8,412 | 0 / 0 | 0.979235 / 0.946031 | **fail / fail** |
| grid_8tex | 1.0 / 1.0 | 0.0886% / 0.2618% | 219 / 408 | 94 / 287 | 125 / 121 | 0.999114 / 0.997384 | pass / pass |
| grid_4tex | 0.0 / 1.0 | 0.0312% / 0.0917% | 77 / 143 | 42 / 119 | 35 / 24 | 0.999688 / 0.999083 | pass / pass |
| grid_2tex | 0.0 / 0.0 | 0.0065% / 0.0327% | 16 / 51 | 10 / 47 | 6 / 4 | 0.999935 / 0.999673 | pass / pass |
| grid_1tex | 0.0 / 0.0 | 0.0020% / 0.0141% | 5 / 22 | 2 / 20 | 3 / 2 | 0.999980 / 0.999859 | pass / pass |
| grid_half_tex | 0.0 / 0.0 | 0.0000% / 0.0019% | 0 / 3 | 0 / 2 | 0 / 1 | 1.000000 / 0.999981 | pass / pass |
| control_constant_mean | 3.162 / 4.0 | 0.700% / 1.400% | 1,730 / 2,182 | 1,126 / 1,457 | 604 / 725 | 0.993014 / 0.986066 | fail / fail |
| control_v_flipped | 6.0 / 8.0 | 0.602% / 1.314% | 1,488 / 2,048 | 515 / 768 | 973 / 1,280 | 0.994001 / 0.986968 | fail / fail |

Gate = p95 ≤ 1.0 px **and** mismatch ≤ 0.5% of truth-mask area. (For the flat
candidate the XOR pixels are all truth-only: the missing relief silhouette band.)

### 2.3 Depth error, strict population: all commonly covered pixels

| candidate | p95 mm (35° / 60°) | RMS % PTV | max % PTV | px > 1 mm | depth gate (35° / 60°) |
|---|---:|---:|---:|---:|---|
| flat | 19.722 / 19.715 | 78.23% / 78.39% | 104.36% / 104.17% | 238,531 / 145,032 | fail / fail |
| grid_8tex | 3.603 / 3.110 | 8.414% / 9.118% | 87.78% / 87.55% | 42,396 / 24,890 | fail / fail |
| grid_4tex | 1.504 / 1.160 | 4.957% / 5.569% | 94.46% / 87.52% | 20,458 / 9,372 | fail / fail |
| grid_2tex | 0.482 / 0.355 | 2.208% / 2.705% | 77.81% / 63.65% | 4,086 / 3,276 | fail / fail |
| grid_1tex | 0.142 / 0.103 | **0.979%** / 1.142% | 33.96% / 39.33% | 1,515 / 1,399 | fail / fail |
| grid_half_tex | 0.038 / 0.026 | 0.346% / 0.529% | 18.20% / 18.60% | 251 / 366 | fail / fail |
| control_constant_mean | 10.794 / 10.491 | 28.96% / 26.73% | 69.12% / 68.60% | 236,417 / 142,853 | fail / fail |
| control_v_flipped | 15.741 / 15.385 | 44.44% / 40.81% | 97.29% / 94.96% | 168,199 / 102,494 | fail / fail |

Depth gate = p95 ≤ 1 mm **and** RMS ≤ 1% PTV **and** max ≤ 5% PTV (all three).
Every candidate has zero candidate-mask depth holes. The large strict maxima
occur at occlusion-fold edges: a tiny height difference flips which branch of
the surface the ray hits first, so the depth jumps by several mm on a very thin
band (e.g. the 0.5-texel candidate: 251 pixels > 1 mm at 35°, p95 0.038 mm).

### 2.4 Depth error, stated-border subset (protocol allows dropping a stated border)

Population: common coverage minus every pixel within 1 output pixel
(8-neighbour dilation) of **either mask's outer boundary** or of a **truth
depth jump > 1 mm between 4-neighbours** (an occlusion fold). Excluded pixels,
35°: 60,272 of 247,050 (kept 186,776; 41,876 truth-jump pixels before
dilation); 60°: 52,720 of 155,868 (kept 103,128; 38,449). This subset is a
diagnostic, reported separately; it is not the strict gate population.

| candidate | p95 mm (35° / 60°) | RMS % PTV | max % PTV | all three depth gates |
|---|---:|---:|---:|---|
| flat | 19.784 / 19.809 | 81.8% / 84.1% | 104.4% / 104.2% | fail / fail |
| grid_8tex | 0.822 / 0.618 | 2.68% / 2.40% | 76.4% / 75.9% | fail / fail |
| grid_4tex | 0.217 / 0.192 | 0.567% / 0.503% | 8.04% / 6.51% | fail / fail (max) |
| grid_2tex | 0.060 / 0.053 | 0.158% / 0.143% | 2.93% / 1.96% | **pass / pass** |
| grid_1tex | 0.019 / 0.016 | 0.0506% / 0.0457% | 0.879% / 1.119% | **pass / pass** |
| grid_half_tex | 0.005 / 0.005 | 0.0152% / 0.0137% | 0.236% / 0.363% | **pass / pass** |
| control_constant_mean | 10.723 / 10.420 | 29.07% / 27.06% | 68.3% / 68.2% | fail / fail |
| control_v_flipped | 15.979 / 15.704 | 45.8% / 42.6% | 95.1% / 95.0% | fail / fail |

### 2.5 Height error of the sampled displacement (view independent)

Evaluated at the 4,718,592 dense sample centres: `e = H_candidate − H_dense`,
in mm and % of H0 PTV.

| candidate | RMS mm | RMS % PTV | max mm | max % PTV | p95 mm | height gate |
|---|---:|---:|---:|---:|---:|---|
| flat | 16.0114 | 78.60% | 21.2701 | 104.42% | 19.7372 | fail |
| grid_8tex | 1.7613 | 8.65% | 16.9031 | 82.98% | 4.4219 | fail |
| grid_4tex | 0.8752 | 4.30% | 9.8759 | 48.48% | 2.1632 | fail |
| grid_2tex | 0.3185 | 1.56% | 4.5763 | 22.47% | 0.7659 | fail |
| grid_1tex | 0.1137 | **0.558%** | 2.1258 | 10.44% | 0.2407 | fail (max) |
| grid_half_tex | 0.0346 | **0.170%** | 0.5709 | **2.80%** | 0.0811 | **pass** |
| control_constant_mean | 6.1469 | 30.18% | 14.7845 | 72.58% | 10.9711 | fail |
| control_v_flipped | 9.4413 | 46.35% | 19.6356 | 96.40% | 16.0453 | fail |

Height gate = RMS ≤ 1% PTV **and** max ≤ 5% PTV.

### 2.6 Gate table (headline)

| plan gate | threshold | authored flat | sampled grids that pass |
|---|---:|---|---|
| silhouette boundary p95 | ≤ 1 px | **fail** (8 / 13 px) | all five: 8tex … half_tex (1.0 / 0.0 px) |
| silhouette area mismatch | ≤ 0.5% truth area | **fail** (2.08% / 5.40%) | all five (≤ 0.262%) |
| depth p95 | ≤ 1 mm | fail | 2tex, 1tex, half_tex both views |
| depth RMS | ≤ 1% PTV | fail | half_tex both views; 1tex at 35° only (60°: 1.142%) |
| depth max, **strict all-common** | ≤ 5% PTV | fail | **none** (finest half_tex: 18.2% / 18.6%) |
| depth max, **stated-border subset** | ≤ 5% PTV | fail | 2tex, 1tex, half_tex both views |
| zero depth holes | 0 | pass (own mask) | all five pass |
| height RMS | ≤ 1% PTV | fail | 1tex, half_tex |
| height max | ≤ 5% PTV | fail | half_tex only (2.80%) |
| POM silhouette | — | — | **NOT_MEASURED by policy** |
| AO | — | — | **NOT_MEASURED** |

**Reading of the gate:** silhouette is measured, and the sampled displaced
geometry passes it at both cameras; the authored flat geometry fails it. Under
the **strict** all-common depth population the plan gate is **not closed** by any
sampled candidate (the depth max gate fails on thin fold-edge bands for all of
them). Under the explicitly labelled **stated-border** depth population, the
0.5-texel grid (`grid_half_tex`: 1536×768 cells, 0.651 mm vertex spacing = 2×
the H0 grid) passes every listed gate at both views; 1-texel and 2-texel grids do
not pass the height gates (and 1tex fails strict RMS at 60°). No claim of a
complete relief gate closure, realism, or AAA parity is made.

## 3. Negative controls and limits of this evidence

* **Negative controls (fail as required).** `control_constant_mean` (mean-height
  block, i.e. correct mean but no relief) gets silhouette p95 3.16 px (35°) /
  4.0 px (60°), mismatch 0.700% / 1.400%, depth max 69% / 68.6% PTV;
  `control_v_flipped` gets 6 / 8 px, 0.602% / 1.314%, depth max 97.3% / 95.0%.
  So the metric is not trivially passing.
* **Not an independent ground truth.** The height geometry is T1-interpolated
  H0 from the same owned MatSynth procedural fixture; T2 would need an analytic
  or resolution-invariant generator. T3 here is geometry truth relative to that
  T1 surface, not a photographic or external reference. No T4/AAA asset or
  screenshot; no SSIM/FLIP; no perceptual test.
* **One region, one fixture, two cameras, one azimuth.** Orthographic only,
  azimuth 90° (tilt along +V), 35° and 60°, 768 px/m output, 4× supersampling,
  coverage threshold α ≥ 0.5. 1 px = 1.302 mm in the image plane; the p95 gate
  is scale-dependent and stated at that scale. No perspective camera, no yaw
  sweep, no curvature, no tiling.
* **Solid convention.** A relief block filled from the dense minimum to the
  height field over a finite 1.0 × 0.5 m rectangle; implicit side walls. An open
  sheet, a different datum, or a different surround (wall/curved trim) would
  produce a different silhouette. No undercuts or back faces of an actual
  trim piece. No POM candidate was rendered against T3 (POM silhouette is
  NOT_MEASURED by policy).
* **Depth metric populations.** Strict stats use all commonly covered output
  pixels (block-mean depth). The stated-border subset (drop 1 px around either
  mask boundary or truth depth jumps > 1 mm) is a separate diagnostic; the
  difference between the two populations is large at fold edges and is reported
  in full in the JSON. Percentages use H0 PTV (20.3699 mm), not the 21.2701 mm
  dense range. No border was dropped from the silhouette or height metrics.
* **Sampled-grid reconstruction is bilinear**, not a triangle mesh with a
  diagonal; no triangle/raster path was tested. The vertical kink profile is
  exact for the bilinear field; the 4× dense field's own Catmull-Rom overshoot
  below H0 min is kept (0.9008 mm) and reported.
* **Not measured here:** T3 normal-angle gate, AO (no dense AO reference),
  GI/shadow/POM self-shadow, temporal/grazing, performance/cost, seam, density,
  anti-repetition, image SSIM/FLIP, sun visibility, second independent verifier,
  CI execution. The external-review "second verifier" box is still unticked.
* **Do not report as "AAA-quality" or as a completed product gate.** This is a
  bounded own-asset T3 micro-readout; its closure-board criterion (`T3 artifact
  exists, silhouette metric measured, label vs T1/T2 explicit`) is met for one
  region and two views.

## 4. Hashes

| artifact | SHA-256 |
|---|---|
| `scripts/matsynth_trim_dense_truth_t3.py` | `f951f80e9fa29076631e1bc8f214cc01ee052613a8f2d00da4bc12643376d548` |
| `docs/design/matsynth-trim-dense-truth-t3-v1/dense_truth_t3_report_v1.json` | `4e691cd0e0f9708d81b27a8f7e0056898152e43a75625b5adb76804b1c8edc2c` |
| `truth_shaded_view_35deg.png` | `698987b297a3b890b9b8142b296f0a21a616b7761f77f66c65d86f2b6d59dbcd` |
| `truth_shaded_view_60deg.png` | `c8a4703993d3ba68f832b6be6b5e76f9e4d68f1dc96d03bb5795e790cb0985f8` |
| `truth_depth_view_35deg.png` | `da5cd0aead30fe3d14d46ac5b60f57566a325a18c9a6ba6956436fa820a08eeb` |
| `silhouette_diff_view_60deg_flat.png` | `6b9cc38d43c49bc9e1401421d729086a021154c42903be8cc32e96dead430f3b` |
| `t3_overview.png` | `485303d8e3c535cabd20821d78e68763c0662fff4b451dbc3ea650f6310d4546` |

The JSON `outputs.images` holds SHA-256 of all 15 PNGs, and `inputs.sha256` the
fixture hashes: `height16.png 43c2ad8f…`, `albedo_srgb.png 00ebe8c8…`,
`normal_gl.png e34a53b6…`, manifest `ca0750ec…`, spec `77ec8fbd…` (full values in
the JSON). All 15 output hashes were re-checked against the files after the
final write. Hash values above are for the final script/JSON (a rerun with any
change to those files changes the JSON hash).
