# MatSynth trim — owned dense-truth micro-readout v1 (R6)

**Date:** 2026-12-21  
**Mode:** ENGINE R&D, Wave B / R6  
**State:** executed owned synthetic readout for **one** region; **not** an
external AAA comparison, not a full renderer proof.

> **v2 addendum (same date):** the normal-truth reading below is
> convention-dependent — v1 compared against the uv-uniform mean of unit
> normals. [Dense truth v2](../matsynth-trim-dense-truth-v2/README.md) adds the
> surface-area-weighted mean-normal truth (h-regen 1.012° mean / 4.662° p95 →
> pass under that truth) and a continuous-limit POM truth (24-layer verdicts
> unchanged; 1024/2048 miss one narrow crossing). v1's measured evidence JSON
> is unchanged.

**Files**

| File | Content |
|---|---|
| `dense_truth_report.json` | all measured numbers, gates, inputs (SHA-256), truth definition, command |
| [`scripts/matsynth_trim_dense_truth.py`](../../../scripts/matsynth_trim_dense_truth.py) | the deterministic script that produced the report |
| [external reference review](../matsynth-trim-external-reference-review.md) | the source table and the dense-truth protocol this is the first run of |

**Command (already run)**

```sh
python3.14 scripts/matsynth_trim_dense_truth.py \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-dense-truth-v1 \
  --region trim_mid_medieval_blocks_05
```

`python3.14` is the host interpreter with numpy 2.4.6 and Pillow 12.3.0. The
default `python3` lacks both; the script exits with a clear message.

## What ran

Region `trim_mid_medieval_blocks_05`: 768×384 px, 1.0×0.5 m, 768 px/m
(1.302 mm/texel), PTV **20.3699 mm**, 16-bit quantisation step 0.003141 mm.
Height decoded with the manifest metric decode; normals GL +Y from
`normal_gl.png`.

1. **Prefilter readout (T1).** 4× Catmull-Rom upsample of the metric height
   (3072×1536, edge clamp), dense normals from central differences of that
   height, then area-mean over each 4×4 footprint → truth normal / truth height.
   Candidates: authored `normal_gl`; finite-difference-from-H0; normal
   regenerated from the box-filtered (prefiltered) height. 288,036 pixels after a
   3-texel border.
2. **Seam readout.** u-wrap adjacent step vs interior adjacent-texel dx (mm).
3. **Parallax depth × layer readout.** Exact vectorised port of `parallax_sample`
   from `matsynth_trim_proof.rs` (same view, max_uv_shift 0.035, clamp sampling,
   24-layer default), compared with the same model at 2048 layers (1024→2048
   convergence: p95 0.0099 mm, max 0.0135 mm, 0 cap hits).

## Measured results (short form)

Normal angle vs area-mean dense truth, degrees (gate mean ≤2°, p95 ≤6°):

| candidate | mean | p95 | max |
|---|---:|---:|---:|
| authored `normal_gl` | 0.912 | 5.032 | 20.27 |
| finite-difference from H0 | 0.860 | 5.034 | 20.09 |
| normal from prefiltered height | 1.190 | **6.770** | 28.75 |

Height round-trip H0 vs area-mean dense height: RMS **0.05346 mm (0.262% PTV)**,
max 0.8042 mm (**3.948% PTV**).

Seam (u wrap): seam p99 4.775 mm vs interior dx p99 4.423 mm → **1.08×**
(p95 2.30×). v is clamped by design. Gate wording must fix its quantile before
this is quoted as pass/fail.

24-layer parallax vs 2048-layer truth (PTV 20.3699 mm):

| gate | value | verdict |
|---|---:|---|
| p95 depth error ≤ 1 mm | **0.8058 mm** | pass |
| RMS ≤ 1% PTV | **2.768% PTV** | **fail** |
| max ≤ 5% PTV | **82.07% PTV (16.72 mm)** | **fail** |
| zero holes | — | NOT_MEASURED (harness has no hole signal) |
| silhouette | — | NOT_MEASURED (POM never changes silhouette) |

191 of 294,912 pixels are >1 mm from truth at 24 layers; 1,067 pixels hit the
24-layer cap. The failure is the expected missed-feature / wrong-intersection
mode of coarse parallax marching.

## Limits

* The dense reference is **interpolation of the same owned samples** (truth class
  T1) — a prefilter self-consistency check, not independent ground truth and not
  proof of realism. It is not AAA, not a capture, and not a blind preference test.
* MatSynth `grow(n)` is resolution-dependent (`scale = n/1024` in the pinned
  masonry/rock code), so regrowing at higher n was **not** used as truth.
* The parallax readout is a layer-resolution check of the proof harness's
  UV-shift model — not a physically parameterised POM, not a ray-traced geometry
  truth. No silhouette, AO, GI, self-shadow, performance, temporal or
  second-verifier measurement was done.

## Evidence hashes

* `scripts/matsynth_trim_dense_truth.py` — see `dense_truth_report.json`
  `reproduce` block; hash recorded in the review document footer.
* `dense_truth_report.json` includes SHA-256 of `height16.png`, `normal_gl.png`,
  `trim_sheet_manifest.json`, `trim_sheet_spec.json`.
