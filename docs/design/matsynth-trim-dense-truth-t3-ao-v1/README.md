# MatSynth trim — dense truth T3 AO v1: own-asset hemisphere AO reference, two cameras

**Date:** 2026-12-21  
**Mode:** ENGINE R&D, Wave F G7c (T3 AO follow-up to the Wave E G7b T3 artifact)  
**State:** executed — own-asset AO reference on one procedural region, two orthographic cameras.  
**Not** an AAA/T4 comparison, not a T2 surface, not a complete plan-gate closure, not an engine-renderer AO proof.

This readout closes the **"AO NOT_MEASURED"** line of the
[G7b T3 README](../matsynth-trim-dense-truth-t3-v1/README.md) for the same T3
geometry and the same cameras. It adds **no** feature-crate code, no renderer
change, no external image, no GPU path. Everything is `numpy` + Pillow, CPU,
deterministic.

**Files**

| File | Content |
|---|---|
| [`dense_truth_t3_ao_report_v1.json`](dense_truth_t3_ao_report_v1.json) | every number, definition, threshold, gate verdict, hash, command |
| [`scripts/matsynth_trim_dense_truth_t3_ao.py`](../../../scripts/matsynth_trim_dense_truth_t3_ao.py) | new deterministic AO script (imports geometry helpers from the G7b T3 script; no duplication of the sweep) |
| [`truth_ao_view_35deg.png`](truth_ao_view_35deg.png) · [`truth_ao_view_60deg.png`](truth_ao_view_60deg.png) | T3 own-asset AO truth at the two cameras, grey 0–255 = AO 0–1 (1 white = unoccluded) |
| [`truth_ao_field_4x.png`](truth_ao_field_4x.png) | the AO field itself on the 3072×1536 dense surface lattice (4× the 768 px/m texel density), independent of camera |
| [`cheap_h0_hemisphere_ao_view_35deg.png`](cheap_h0_hemisphere_ao_view_35deg.png) · [`cheap_h0_hemisphere_ao_view_60deg.png`](cheap_h0_hemisphere_ao_view_60deg.png) | cheap candidate AO: H0 768×384 height map, 8 samples × 12 steps, same cameras / 4× SS |
| [`ao_error_cheap_h0_hemisphere_view_35deg.png`](ao_error_cheap_h0_hemisphere_view_35deg.png) · [`ao_error_cheap_h0_hemisphere_view_60deg.png`](ao_error_cheap_h0_hemisphere_view_60deg.png) | \|AO candidate − AO truth\| colour ramp 0–0.25 AO units, black = outside truth mask |
| [`shipped_matsynth_ao_ao_view_35deg.png`](shipped_matsynth_ao_ao_view_35deg.png) · [`shipped_matsynth_ao_ao_view_60deg.png`](shipped_matsynth_ao_ao_view_60deg.png) | the fixture's own `ao.png` (MatSynth local height AO) sampled the same way |
| [`ao_error_shipped_matsynth_ao_view_35deg.png`](ao_error_shipped_matsynth_ao_view_35deg.png) · [`ao_error_shipped_matsynth_ao_view_60deg.png`](ao_error_shipped_matsynth_ao_view_60deg.png) | its error maps, same ramp |
| [`t3_ao_overview.png`](t3_ao_overview.png) | contact sheet: truth AO, cheap AO, cheap error, shipped AO, shipped error × both views |
| [G7b T3 README](../matsynth-trim-dense-truth-t3-v1/README.md) | the geometry/silhouette/depth readout this follows (unchanged) |
| [external reference review](../matsynth-trim-external-reference-review.md) §4.3 | the plan's only AO gate (MAE ≤ 0.05) |

**Command (already run, from the repo root)**

```sh
python3.14 scripts/matsynth_trim_dense_truth_t3_ao.py \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-dense-truth-t3-ao-v1 \
  --region trim_mid_medieval_blocks_05
```

`python3.14` = 3.14.6, numpy 2.4.6, Pillow 12.3.0, macOS arm64. This run took
**623.8 s** (truth AO 587.8 s, cheap AO 3.8 s, T3 view sweeps 10.1 s; timing
only, host load dependent — an identical-budget run before the hash-shift
change took 337.8 s). Numbers are deterministic: the reference field repeat on
3000 points is **bitwise identical**. Defaults `--px-per-m 768 --supersample 4
--views 35,60`; the camera/grid construction is the same code as G7b T3.

![T3 AO overview](t3_ao_overview.png)

## 0. Answer in one screen

1. **A T3 own-asset AO reference exists for the same geometry and cameras.**
   Geometry is the G7b T3 displaced solid: top `z = dense(x,y) − min(dense)` on
   the 1.0 × 0.5 m rectangle, solid `0 ≤ z ≤ H(x,y)`, dense = 4× Catmull-Rom
   upsample of the owned `trim_mid_medieval_blocks_05` H0 height. Cameras are
   the same orthographic 35° and 60° (azimuth 90°) views, 768 px/m, 4×
   supersampling, 800×356 and 800×239 px. **Same truth mask sizes as G7b:
   247,050 / 155,868 px.**
2. **AO operator (named, not plan-mandated).** Cosine-weighted hemisphere AO
   about the T1 dense height-field normal: `AO(p) = 1/π ∫ V(p,ω) (n·ω) dω`,
   AO = 1 fully unoccluded. 16 fixed deterministic Hammersley/Malley hemisphere
   directions per surface sample (per-point shift from a 64-bit integer hash),
   24 geometric march steps from 0.5 mm to 0.30 m against the solid. The AO
   field is evaluated at **all 3072×1536 dense samples (4× texel density)** and
   each camera averages it over its covered 4×4 supersample hit points.
3. **Truth AO is not near-trivial on this relief.** Truth-mask mean AO
   **0.9072 / 0.9071**; mean hemisphere occlusion **0.09284 / 0.09287**.
   Occluded fraction (AO < 0.5) is **4.66% / 4.20%** of truth-mask pixels;
   fully-unoccluded-ish (AO ≥ 0.95) is 69.05% / 69.52%; median 0.9918 / 0.9922;
   min 0.0645 / 0.0712. So most of the surface is open, with real dark cavities.
4. **The cheap height-map candidate passes the plan AO gate.**
   `cheap_h0_hemisphere` = same hemisphere operator, but on the authored
   768×384 H0 height map, normals from H0 differences, **8 samples × 12 march
   steps** (≈64× fewer height evaluations than the reference): MAE
   **0.0218 / 0.0216** (gate ≤ 0.05 → **pass** at both views), p95
   **0.0902 / 0.0936**, max **0.4375**, RMS 0.0395 / 0.0412, signed bias
   +0.0096 / +0.0097 (slightly less occluded than truth). Its occluded
   fraction is 3.45% / 2.77% vs truth 4.66% / 4.20% (Δ 0.0121 / 0.0143).
5. **This readout's own supplementary gate (no plan threshold exists for
   these):** p95 ≤ 0.15, \|Δ occluded fraction\| ≤ 0.02, AO finite.
   `cheap_h0_hemisphere` **passes at both views**; the absolute-error tail and
   the occluded-class IoU (0.645 / 0.522) are the honest weak points.
6. **The shipped MatSynth AO map passes only the plan MAE gate.** The fixture
   `ao.png` (MatSynth `Material.ao()`, local height AO over 8 directions ×
   3 radii, gray/255) gets MAE **0.0401 / 0.0425** (≤ 0.05 pass) but p95
   **0.168 / 0.179** and Δ occluded fraction **0.0391 / 0.0390** — it marks
   only 0.74% / 0.29% of pixels as occluded where the hemisphere truth says
   4.66% / 4.20% (occluded-class IoU 0.158 / 0.068). **It fails the
   supplementary gate**; its MAE pass hides that it under-calls occlusion.
7. **Negative control fails as required.** `control_constant_unoccluded`
   (AO = 1 everywhere) has MAE **0.0928 / 0.0929** → plan gate **fail**.
8. **Convergence.** On 3000 deterministic dense-lattice points, the reference
   budget (16×24) differs from an independent high-quality set (64×48,
   different direction shift) by mean \|Δ\| **0.0213**, p95 0.0781, r 0.9793 —
   a *per lattice sample* Monte-Carlo statistic (the output pixel averages
   ~16 subsamples); truncating the march to 0.15 m changes mean \|AO\| by
   only 0.0041. Exact repeat is bitwise identical.
9. **Label and limits.** This is **T3 own-procedural** (own MatSynth trim
   fixture) — **not AAA/T4**, not T2, not a photographic reference. One
   region, two orthographic cameras, one azimuth; a named AO operator; no
   engine-renderer AO implementation was run; no second independent verifier;
   no GI/temporal/performance.

## 1. What was built

### 1.1 Geometry and cameras (unchanged from G7b T3)

* Region `trim_mid_medieval_blocks_05`, 768×384 px, 1.0×0.5 m, 768 px/m
  (1.30208 mm/texel), seed 128034743844866. H0 PTV = 20.3699 mm. Decode and
  dense 4× Catmull-Rom (a = −0.5, edge clamp) exactly as in
  [`scripts/matsynth_trim_dense_truth_t3.py`](../../../scripts/matsynth_trim_dense_truth_t3.py):
  `z_dense = dense − min(dense)`, dense range 21.2701 mm, 3072×1536 samples
  (0.3255 mm spacing).
* Solid: `0 ≤ z ≤ H(x,y)` over the rectangle, top is the dense field, implicit
  vertical side walls; outside the rectangle is empty (no ground plane, no
  sky dome, no surrounding trim).
* Cameras: orthographic, polar 35° / 60° from +Z, azimuth 90° (tilt along +V),
  image `x = X`, `y_down = −Y cosθ + z sinθ`, 768 px/m output, 4× supersampling,
  16 px margin → 800×356 and 800×239 px. The truth mask is coverage α ≥ 0.5.
  The visible hit point of each supersample is the G7b T3 column-sweep
  `(x, Ybase, z)` — the AO is evaluated on the *same* T3 surface.
* Input hashes are in the JSON: `height16.png 43c2ad8f…`, `ao.png bb7841ef…`,
  manifest `ca0750ec…`, spec `77ec8fbd…`; G7b T3 script
  `f951f80e…d548` (unchanged).

### 1.2 The AO truth operator (explicit)

```
AO(p) = (1/π) · ∫over hemisphere about n(p) of  V(p,ω) · (n(p)·ω) dω ∈ [0,1]
```

* `n(p)` = T1 dense height-field central-difference normal, +z oriented —
  the same normal the G7b T3 truth-shaded image uses.
* `V` = 1 unless the ray from `p` along `ω` enters the solid at one of the
  fixed geometric march steps (`t_k = t0·(t1/t0)^((k+0.5)/steps)`,
  t0 = 0.5 mm, t1 = 0.30 m, **24 steps**). A step is a hit iff inside the
  rectangle and `0 ≤ z ≤ H(x,y)`. Rays leaving the rectangle, going below
  z = 0 or exceeding the field are unoccluded.
* **Hemisphere samples:** 16 Hammersley points `(i+0.5)/16,
  radical_inverse_2(i)`, mapped by Malley's method to cosine-weighted local
  directions `(√u cos 2πv, √u sin 2πv, √(1−u))`, then rotated per surface
  sample by a **fixed deterministic SplitMix64 integer-hash**
  Cranley-Patterson shift pair (salts `0xC0FFEE01`, `0x5EEDBEEF`), then into
  the surface tangent frame. No RNG object or state; integer arithmetic only.
* **AO field resolution / 4× supersampling:** the field is evaluated at all
  3072×1536 dense surface samples = 4× the 768 px/m fixture texel density
  (not at output-pixel centres). Each camera then samples that field at the
  visible supersample hit point of its 4×4 subpixel grid and averages AO over
  the covered subpixels of the output pixel (mean covered subsamples per
  truth-mask pixel = 15.992 both views). So an output pixel AO is the
  4×-supersampled mean of the surface AO at the T3 hits.

### 1.3 Candidates

| candidate | height/normal source | samples × steps | why defensible |
|---|---|---:|---|
| **`cheap_h0_hemisphere`** | authored H0 768×384, bilinear; H0 finite-diff normal | 8 × 12 | same AO operator, visibly cheaper budget: 16× fewer AO lattice samples (294,912 vs 4,718,592) and 4× fewer sample-steps ⇒ ≈64× fewer height evaluations than the reference. Tests whether the 4× dense lattice and 16×24 budget are needed. |
| `shipped_matsynth_ao` | fixture `ao.png` cropped (gray8/255), bilinear, no recomputation | asset map | what the T1 asset ships today: MatSynth `Material.ao()` local height AO, 8 directions × 3 radii (manifest channel `ao`). A different, cheaper AO operator; same T3 hit points and 4× SS. |
| `control_constant_unoccluded` | — | AO = 1 | negative control: fully unoccluded everywhere; its error is the mean occlusion. |

The cheap candidate is evaluated at the **same T3 visible hit points** and the
same camera/4× SS; only its height source, normal, sample count and march
budget are cheaper. (Candidate AO is defined on its own H0 lattice; sampling
is bilinear, edge-clamped, same convention as the T3 field sampler.)

### 1.4 Thresholds

| gate | threshold | source |
|---|---:|---|
| **AO MAE vs dense AO reference** | **≤ 0.05** (AO units, 0–1) | **plan**: external reference review §4.3 / completion report 6.5 — the only AO gate the plan states |
| AO p95 absolute error | ≤ 0.15 | **THIS READOUT ONLY** — no plan p95 AO threshold exists |
| \|Δ occluded fraction\| (AO < 0.5) | ≤ 0.02 | **THIS READOUT ONLY** — no plan occluded-fraction threshold exists |
| AO finite inside truth mask | 0 non-finite | **THIS READOUT ONLY** |

"Occluded fraction" is reported two ways: **mean hemisphere occlusion**
`1 − mean(AO)` (the average blocked fraction of the hemisphere) and
**pixel occluded fraction** = fraction of truth-mask pixels with AO < 0.5.
Both are in the JSON; the supplementary gate uses the pixel threshold. AO is
dimensionless with 1 = fully unoccluded, 0 = fully occluded. The plan's
MAE threshold is quoted from §4.3 ("AO | MAE vs dense AO reference | ≤ 0.05").

## 2. Measured results

### 2.1 Truth AO per view (truth mask pixels)

| view | mask px | AO mean | median | p05 | p25 | p95 | min | mean hemisphere occlusion (1−AO) | occluded frac AO<0.5 | AO≥0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 35° | 247,050 | 0.9072 | 0.9918 | 0.510 | 0.903 | 1.000 | 0.0645 | 0.09284 | **4.66%** | 69.05% |
| 60° | 155,868 | 0.9071 | 0.9922 | 0.517 | 0.907 | 1.000 | 0.0712 | 0.09287 | **4.20%** | 69.52% |

The AO truth is not constant: ~5% of truth-mask pixels are strongly occluded
(AO < 0.5) and another ~26% are moderately occluded (0.5 ≤ AO < 0.95).
All truth-mask pixels have finite AO in both views (0 holes); the AO field
image covers the whole 3072×1536 dense lattice (mean 0.9045).

### 2.2 AO error vs the T3 AO truth (truth-mask population)

| candidate | view | MAE | median abs | p95 abs | p99 abs | max abs | RMS | mean signed | occluded frac truth → cand | Δ occl frac | occluded IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cheap_h0_hemisphere | 35° | **0.0218** | 0.0072 | **0.0902** | 0.1477 | 0.4375 | 0.0395 | +0.0096 | 4.66% → 3.45% | 0.0121 | 0.645 |
| cheap_h0_hemisphere | 60° | **0.0216** | 0.0070 | **0.0936** | 0.1628 | 0.4375 | 0.0412 | +0.0097 | 4.20% → 2.77% | 0.0143 | 0.522 |
| shipped_matsynth_ao | 35° | **0.0401** | 0.0226 | 0.1682 | 0.2534 | 0.4974 | 0.0660 | +0.0114 | 4.66% → 0.74% | 0.0391 | 0.158 |
| shipped_matsynth_ao | 60° | **0.0425** | 0.0228 | 0.1792 | 0.2485 | 0.4537 | 0.0694 | +0.0131 | 4.20% → 0.29% | 0.0390 | 0.068 |
| control_constant_unoccluded | 35° | 0.0928 | 0.0082 | 0.4900 | 0.6820 | 0.9355 | 0.1905 | +0.0928 | 4.66% → 0% | 0.0466 | 0 |
| control_constant_unoccluded | 60° | 0.0929 | 0.0078 | 0.4831 | 0.6132 | 0.9288 | 0.1879 | +0.0929 | 4.20% → 0% | 0.0420 | 0 |

Mean hemisphere occlusion of the candidates: cheap 0.0833 / 0.0832, shipped
0.0814 / 0.0798 (truth 0.09284 / 0.09287) — all slightly under-call occlusion.
Fraction of pixels with abs error > 0.05: cheap 15.1% / 13.4%, shipped 17.9% /
19.1%. Fraction > 0.10: cheap 3.8% / 4.2%, shipped 10.6% / 12.6%. The cheap
candidate's error is concentrated at cavity edges (see the overview error maps);
its p95 passes the readout threshold but the max is 0.4375 on thin bands.

### 2.3 Gate verdicts

| gate | threshold | source | cheap_h0_hemisphere 35° / 60° | shipped MatSynth AO | control AO=1 |
|---|---:|---|---|---|---|
| **AO MAE** | ≤ 0.05 | **plan §4.3** | **pass / pass** (0.0218 / 0.0216) | pass / pass (0.0401 / 0.0425) | **fail / fail** (0.0928 / 0.0929) |
| AO p95 | ≤ 0.15 | this readout | **pass / pass** (0.0902 / 0.0936) | **fail / fail** (0.1682 / 0.1792) | fail / fail (0.4900 / 0.4831) |
| \|Δ occluded frac\| | ≤ 0.02 | this readout | **pass / pass** (0.0121 / 0.0143) | **fail / fail** (0.0391 / 0.0390) | fail / fail (0.0466 / 0.0420) |
| AO finite in mask | 0 non-finite | this readout | pass / pass | pass / pass | pass / pass |
| **all supplementary** | | this readout | **pass / pass** | **fail / fail** | fail / fail |
| **plan AO gate** | | plan | **pass / pass** | pass / pass | fail / fail |

**Honest reading.** The plan's AO gate is only the MAE line, and it is
crossed by both a cheap H0 hemisphere candidate (0.0216–0.0218) and the
shipped MatSynth AO map (0.0401–0.0425) — so **the plan MAE gate alone is not a
strong discriminator here**. The readout's own p95 + occluded-fraction
thresholds separate them: the cheap candidate passes both at both views; the
shipped map's low MAE hides that it calls almost nothing occluded (occluded
IoU 0.16 / 0.07 vs 0.65 / 0.52 for the cheap candidate). The AO=1 control
fails, so the metric is not trivially passing. This is a **single own-procedural
region**; do not read it as AAA quality or a full product gate closure.

## 3. Truth convergence and determinism

All checks are on the same 3000 deterministic dense-lattice points (RNG seed
20261222, `np.random.default_rng` used only to pick the subset; no randomness
in the AO itself).

| check | result |
|---|---|
| reference (16 samples × 24 steps) vs independent high-quality set (64 samples × 48 steps, shift seed 0.31) | mean abs Δ **0.0213**, p95 **0.0781**, max 0.1875, signed −0.0040, Pearson **0.9793** |
| march horizon 0.15 m vs 0.30 m (same 16×24 budget) | mean abs Δ **0.0041**, p95 0.0625, max 0.1875 |
| exact repeat of reference budget on the subset | **bitwise identical: true** |
| AO finite inside truth mask (both views) | **true**, 0 non-finite |

Interpretation: the per-lattice-sample residual vs a 4× larger sample set
(mean 0.0213 AO) is Monte-Carlo sampling error; the output pixel is the mean
of ~16 supersample values, so the per-pixel residual is expected to be
smaller (a per-pixel independent-seed rerun was **not** measured). The finite
0.30 m horizon matters little at this relief (Δ 0.0041 mean).

## 4. Limits (do not over-claim)

* **Truth class:** T3 own-procedural, own MatSynth trim fixture, own displaced
  height field. The height is the T1 4× Catmull-Rom upsample of H0 (no T2
  surface exists). **Not AAA/T4.** Not a photographic/captured reference.
* **AO operator is ours, named here:** cosine-weighted hemisphere about the
  smooth dense normal, finite 0.30 m horizon, empty outside the rectangle, no
  ground plane or sky dome. A uniform-hemisphere or sky-visibility operator,
  or an AO with the block sitting on a floor, would differ.
* **Fixed budget:** 16 hemisphere samples × 24 geometric march steps at
  3072×1536 dense samples; per-sample MC residual ~0.021 mean abs vs the
  64×48 set. Could miss very thin occluders between steps. No MIS/importance
  beyond cosine weighting.
* **One region, two orthographic cameras (35°, 60°), one azimuth, 768 px/m,
  α ≥ 0.5 mask.** No perspective, yaw sweep, tiling, seam, or temporal check.
* **The plan has only the AO MAE ≤ 0.05 gate**; the p95, occluded-fraction and
  finiteness thresholds are **this readout's own**, stated above, and are not
  claimed as plan gates.
* **Shipped MatSynth AO is a different operator** (local height AO, 8 dirs ×
  3 radii), not an independent truth; its MAE pass with failing p95/occluded
  fraction is a finding, not an endorsement.
* **Not measured:** engine-renderer AO implementation vs this truth, GI /
  shadows / POM self-shadow, normal-angle gate, temporal, performance, seam,
  density, image SSIM/FLIP, a second independent verifier, CI execution,
  external matched peer / AAA (T4).
* **No feature crate, renderer, shader or runtime code changed.** Script +
  docs only. The AO field/reference lives only in this readout.
* **Runtime is host-load dependent** (623.8 s this run vs 337.8 s on a
  same-budget earlier run before the deterministic-hash shift change).

## 5. Hashes

| artifact | SHA-256 |
|---|---|
| `scripts/matsynth_trim_dense_truth_t3_ao.py` | `e6ac5286c366ad2170fdcc7e3dd38d14576f5ee562f591029796d2926b2cf1d8` |
| `docs/design/matsynth-trim-dense-truth-t3-ao-v1/dense_truth_t3_ao_report_v1.json` | `beaabcb831bdb7d82fdba2b9b94e0e5ec761fd086d0fcd64c192174bb2f6e1d1` |
| `t3_ao_overview.png` | `61e9a8fe88c8a62adbd28a7cbab8cf802c80850a62de6eb80d850027191e729a` |
| `truth_ao_field_4x.png` | `2e19ef28d3f563f303b7180118c3082d6c511ed3cf71a381d0e26360204dfdcb` |
| `truth_ao_view_35deg.png` | `d7f16157ad740f51986b4075b1581bfba6729113d614ea6961c799ef25fad96a` |
| `truth_ao_view_60deg.png` | `7ac52aea5463cbca2c67365d7cc9f414043f6ff17b0c28d201686b5defaa97ce` |
| `ao_error_cheap_h0_hemisphere_view_35deg.png` | `91b6527cb71fee9b134e841e5fb68bfc89ce850aba280cd727ba9d7a417ff851` |
| `ao_error_cheap_h0_hemisphere_view_60deg.png` | `4331a3d6a9a652007e929583d67ad2327be78b01213b9c87850b7fd854bc9750` |
| `ao_error_shipped_matsynth_ao_view_35deg.png` | `609ff959117f606597ef79c3566230dd75d72f043074a7017985970103130e81` |
| `ao_error_shipped_matsynth_ao_view_60deg.png` | `94100db972ab5fbd2dbe4afdd595495326f6a8b7d7c67a7ff44cc9b049184a39` |
| `cheap_h0_hemisphere_ao_view_35deg.png` | `113442c0e7e360d9b22c04bfaa4a815cc7e0550c59e17ebe852ff6bbc271b10b` |
| `cheap_h0_hemisphere_ao_view_60deg.png` | `d7535e710d1bf675417d604966f0e2b6c20f920a22bac51beac60400725f85e5` |
| `shipped_matsynth_ao_ao_view_35deg.png` | `992f7c99741c8f45610cefc0c4e876c0d4924d9b5c78d01a84b711bd7735ee21` |
| `shipped_matsynth_ao_ao_view_60deg.png` | `7a42322b824e11ed685a29f1eacc6bee0fec37437e1b46c8d5070015f9f8aa92` |

The JSON `outputs.images` holds SHA-256 of all 12 PNGs and was re-checked
against the files after the final write. `inputs.sha256` holds the fixture
hashes and both script hashes (`matsynth_trim_dense_truth_t3.py` is unchanged
at `f951f80e9fa29076631e1bc8f214cc01ee052613a8f2d00da4bc12643376d548`).
All hash values above are for the final script/JSON (rerunning after any
change to those files changes the JSON hash).
