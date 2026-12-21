# MatSynth causal relief parity sweep v1 (R3)

**Date:** 2026-12-21
**Mode:** ENGINE R&D
**State:** sweep complete — **no lobe budget or amplitude setting restores parity**; 24 lobes remains the best
measured lobe-budget result. This is not a parity claim.

Prior baseline: [after-height-fix capture](../matsynth-causal-relief-after-height-fix/README.md) — 320×240,
1.8 m tile, 16×16 texels, 0.045 m height amplitude, HoloPrism vs 24-lobe Gaussian.
That baseline is reproduced here (SSIM 0.818789 / PSNR 17.36385 dB full frame;
central 200×140 crop SSIM 0.740734 / PSNR 14.689167 dB; 42,791 accepted pixels; receipt
`shared_depth_max_ndc_error` 1.1920929e-7). Metric values match the prior baseline to printed
precision; the re-rendered HoloPrism PNG is pixel-near-identical (SSIM 1.000000, PSNR 90.45 dB)
rather than byte-identical — the PNG bytes are not a stable identity tick.

## What changed in the capture code

Only `crates/foreplay-player/src/bin/fernbank_island/rt_proving_ground/gaussian_relief_capture.rs` was edited
(+ this new directory). The capture now reads two explicit environment knobs, still written to the
directory passed to `--rt-gaussian-relief`:

| Knob | Default | Meaning |
|---|---:|---|
| `FOREPLAY_GAUSSIAN_RELIEF_LOBES` | 24 | Requested lobe budget. Clamped to `MAX_GAUSSIAN_RELIEF_LOBES` = 64. |
| `FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M` | 0.045 | Height amplitude used when building the MatSynth tile. |

The 64-lobe cap is structural, not a preference: `MatsynthGaussianReliefGpu` stores exactly
`[ReliefLobeGpu; MAX_GAUSSIAN_RELIEF_LOBES]` (64) and both WGSL evaluators loop
`min(lobe_count, 64u)`. Requests of 96 and 192 are recorded with
`lobe_budget_clamped: true`, `effective_lobe_budget: 64`, and produce byte-identical captures to 64.
Raising the cap needs a render-crate / shader layout change, outside this task's write scope.

The receipt now also records `requested_lobe_budget`, `effective_lobe_budget`, `lobe_budget_cap`,
`lobe_budget_clamped`, `height_amplitude_m`, and a `fit_diagnostics` block (offline, read-only measurements
of the fitted relief): texel-node fit residual, dense (64×64) fit-vs-HoloPrism height and slope RMS,
the half-texel remap check, the Gaussian slope bound, the HoloPrism Lipschitz bound, `env_amp`
values, and the eval shader's AO `slope_term` for both representations.

## Protocol (unchanged from the corrected baseline capture)

- 320×240, one `WetBasalt` `MatsynthCausalTile` (`matsynth_bundle().rock_face`), 1.8 m, 16×16 texels
  (112.5 mm/texel), one `WorldFieldCell32`, radiative feedback disabled.
- Identical camera (`center + 3.1*normal + 0.24*tangent`, 37° vertical FOV) and light
  (`-(0.57*normal + 0.75*tangent + 0.32*bitangent)`, RGB `[1.0,0.91,0.79]`, intensity 3.4) for both modes.
- HoloPrism rendered first, temporal history reset, Gaussian fit/render on the same scene.
- Metrics: ffmpeg 9.0.2 `ssim` / `psnr` filters on the sRGB PNG pair — full 320×240 and central
  200×140 crop at offset (60, 50) (`crop=200:140:60:50`).
- **Coverage matters:** `accepted_pixels` is the count of pixels where the Gaussian branch was used
  (`gaussian_depths hit == 1`). Other pixels fall back to the HoloPrism/tile path, so a setting
  that loses coverage gets an artificially HoloPrism-looking comparison.
- Adapter: `Apple M5 (Metal) - Driver:  [IntegratedGpu]`, island seed 5063543852120493643,
  basalt centre (-12.0, 3.8194058, -108.0).

### Reproduce

```sh
# full sweep (isolated target dir), builds then runs all eight captures and recomputes metrics
CARGO_TARGET_DIR=/tmp/foreplay-relief-parity-target \
  bash docs/design/matsynth-causal-relief-parity-sweep-v1/run_sweep.sh

# one point, as used for every row below
CARGO_TARGET_DIR=/tmp/foreplay-relief-parity-target \
FOREPLAY_GAUSSIAN_RELIEF_LOBES=24 \
FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M=0.045 \
  cargo run -p foreplay-player --bin fernbank_island -- \
    --rt-gaussian-relief docs/design/matsynth-causal-relief-parity-sweep-v1/lobes-24

python3 docs/design/matsynth-causal-relief-parity-sweep-v1/measure_parity.py \
  docs/design/matsynth-causal-relief-parity-sweep-v1
```

Every point is captured into its own `lobes-<requested>/` or `amp-<value>/` directory because the
capture overwrites fixed filenames. Raw measurements, ffmpeg commands, artifact SHA-256s and receipt
fields are in [sweep_metrics.json](sweep_metrics.json); the rolled-up record is [manifest.json](manifest.json).

## Lobe budget sweep (height amplitude 0.045 m)

| requested | effective | fitted | accepted px | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **24** | **24** | 24 | 42,791 | **0.818789** | **17.363850** | **0.740734** | **14.689167** | 131.9 / 81.6 |
| 48 | 48 | 48 | 42,742 | 0.785803 | 15.911098 | 0.704636 | 13.385519 | 131.9 / 70.6 |
| 64 | 64 | 64 | 41,727 | 0.790006 | 15.806737 | 0.711152 | 13.172819 | 131.9 / 67.9 |
| 96 | 64 (clamped) | 64 | 41,727 | 0.790006 | 15.806737 | 0.711152 | 13.172819 | 131.9 / 67.9 |
| 192 | 64 (clamped) | 64 | 41,727 | 0.790006 | 15.806737 | 0.711152 | 13.172819 | 131.9 / 67.9 |

All 24–64 lobe images are distinct files (the 64/96/192 captures are byte-identical).
24 lobes is the best lobe-budget result; 64 lobes costs 0.0288 full-frame SSIM / 0.0296 crop SSIM
and 1.56 dB / 1.52 dB PSNR versus 24. **No budget improves parity.**

## Height amplitude sweep (24 lobes)

| height amp (m) | accepted px | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |
|---:|---:|---:|---:|---:|---:|---:|
| **0.045** | **42,791** | **0.818789** | **17.363850** | **0.740734** | **14.689167** | 131.9 / 81.6 |
| 0.06 | 42,499 | 0.782519 | 16.033944 | 0.687806 | 13.464283 | 131.9 / 71.6 |
| 0.09 | 37,893 | 0.793377 | 16.008831 | 0.666372 | 13.199961 | 131.0 / 69.4 |
| 0.18 | **12,202** | 0.908436 | 20.425141 | 0.746696 | 16.043109 | 129.0 / 98.6 |

`amp-0.18` has the highest SSIM/PSNR, but it is **not a valid parity win**: accepted Gaussian
pixels collapse from 42,791 to 12,202 (28.5 % of baseline coverage; 15.9 % of the frame). The
missing pixels fall back to the HoloPrism branch, so the "improved" image is mostly HoloPrism.
0.06 / 0.09 m are worse on both metrics and also lose coverage. Lower amplitudes were not tried
because the capture's macro-plane guard rejects `height_amp < 2 * 0.016914 = 0.033827 m`.
No amplitude setting restores parity at equal coverage.

## What the diagnostics say (fit capacity is not the bottleneck)

| budget | texel-node fit RMS (mm) | fit-vs-HoloPrism dense height RMS (mm) | fit-vs-HoloPrism dense slope RMS (m/m) | Gaussian slope bound (per UV) | HoloPrism Lipschitz bound | AO `slope_term` Gauss / Holo | `env_amp` Gauss / Holo (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 3.573 | 4.414 | 0.0809 | 2.568 | 0.15985 | 0.5622 / 0.0740 | 0.02055 / 0.01296 |
| 48 | 2.672 | 4.408 | 0.0896 | 3.722 | 0.15985 | 0.6505 / 0.0740 | 0.02055 / 0.01296 |
| 64 | 2.254 | 4.130 | 0.0868 | 4.366 | 0.15985 | 0.6858 / 0.0740 | 0.02055 / 0.01296 |

- More lobes **do** fit the 16×16 texel nodes better (RMS 3.573 → 2.254 mm, max 10.51 → 5.09 mm),
  and the dense height difference to HoloPrism falls slightly (4.414 → 4.130 mm) — yet the dense
  **slope** error does not improve (0.0809 → 0.0868 m/m) and both SSIM and PSNR get worse.
  The image also gets monotonically darker: crop mean luma 81.6 → 70.6 → 67.9 vs HoloPrism 131.9.
- The Gaussian path reuses the HoloPrism AO + directional self-shadow shader code but supplies a
  **16× looser conservative slope bound** (2.568 vs 0.15985 per UV at 24 lobes; 27× at 64 lobes).
  In `crates/foreplay-render/src/rays_house/causal_matsynth.rs` the eval shader computes
  `slope_term = clamp(lip_s/(lip_s+2),0,1)` and
  `holoprism_ao = clamp(1 - 0.55*depth_def*slope_term, 0.20, 1.0) * tex_ao`, with
  `depth_def = clamp((env_amp - jet.h)/(2*env_amp),0,1)`; the same `lip_s` also sets
  `crest_slope` and the shadow-march step. The Gaussian `lip_s` is an additive bound over
  `|amplitude|` of every lobe (`fit.maximum_slope()*size`), so it grows with the budget even when the
  actual field does not get steeper. The resulting AO term (0.56 vs 0.074) and `env_amp` differ
  strongly and the luma drop tracks the bound exactly. This is the strongest concrete cause
  candidate — a bound certified for ray intersection is being reused as an AO/shadow heuristic.
- Fit target mismatch: `fit_gaussian_relief` targets all 256 texel node heights at
  `uv = index/15`, while HoloPrism shades the 16-term 4×4 cosine-Chebyshev transform compiled from
  cell-centre samples (`(index+0.5)/16`). I tested the half-texel/scale remap
  (`uv*15/16 + 1/32`) in the diagnostic: dense height RMS only moves 4.414 → 4.271 mm at 24 lobes
  (4.130 → 4.008 mm at 64), and HoloPrism-vs-texel-bilinear moves 3.670 → 3.561 mm. So UV
  registration is **not** the main gap; the real gap is that the Gaussian fit converges to the
  non-band-limited texel-node field, not to the band-limited field HoloPrism actually shades.
  (Scale table is fixed too: sigma ∈ {0.7, 1.4, 2.8} texel isotropic and {2.6, 0.8} grain-aligned.)

## Next probes (outside this task's write scope — render crate / shaders)

1. **Bound-as-AO probe (highest priority):** in the eval shader, decouple the certified
   intersection bound from the shading AO/self-shadow heuristic — use a local sampled gradient
   magnitude for `slope_term`/`crest_slope`, or a representation-independent bound. Re-run this
   sweep at 24/48/64 lobes and compare crop luma and SSIM.
2. **Fit-target probe:** fit lobes to samples of the HoloPrism cosine surface (e.g. dense 32×32
   evaluation) instead of the 16×16 texel nodes, and/or jointly least-squares refine amplitudes/
   centres after matching pursuit; use dense fit-vs-HoloPrism slope RMS as the objective.
3. **Scale probe:** widen the sigma grid to low-frequency scales that can express the 4×4 cosine
   field (the current table stops at ~2.8 texels ≈ 0.19 UV); compare dense slope error.
4. **Coverage-matched metric:** restrict SSIM/PSNR to the Gaussian-accepted pixels and hold
   accepted coverage equal across settings; the current whole-frame/crop numbers include fallback
   pixels and are not coverage-matched.

## Artifacts

- Lobe budget captures: [lobes-24](lobes-24/), [lobes-48](lobes-48/), [lobes-64](lobes-64/),
  [lobes-96](lobes-96/), [lobes-192](lobes-192/)
- Amplitude captures: [amp-0.06](amp-0.06/), [amp-0.09](amp-0.09/), [amp-0.18](amp-0.18/)
- Each directory: `fernbank_holoprism.{png,hdr}`, `fernbank_gaussian.{png,hdr}`,
  `fernbank_gaussian_depth_delta.png`, `gaussian_relief_receipt.json`, `stdout.log`, `stderr.log`
- [sweep_metrics.json](sweep_metrics.json) (per-capture metrics, luma, ffmpeg commands, SHA-256),
  [manifest.json](manifest.json), [measure_parity.py](measure_parity.py), [run_sweep.sh](run_sweep.sh)

Limitations: one 320×240 capture, one basalt tile at 112.5 mm/texel (far below hero-trim density),
one camera and one light; 96/192 lobe requests were clamped to 64, not truly evaluated; SSIM/PSNR
are not coverage-matched; the AO-bound cause is a shader-source + measured-bound inference, not yet
a controlled ablation. HEAD moved from e4114fd to 8257866 during the work (other agents); only the
capture file and this directory are authored by this task.
