# MatSynth causal relief parity fix v1 (R3 / G1) — local-slope shading heuristic

**Date:** 2026-12-21
**Mode:** ENGINE R&D
**State:** shader fix landed and measured — **large gain at unchanged coverage and identical
intersection data; not parity**. 24-lobe full-frame SSIM 0.818789 → **0.975739**, central-crop
SSIM 0.740734 → **0.946128**; coverage 42,791 accepted pixels in both.

Prior work: [parity sweep v1](../matsynth-causal-relief-parity-sweep-v1/README.md) diagnosed the
Gaussian branch's certified additive Lipschitz bound (2.568 per UV at 24 lobes vs HoloPrism
0.15985) being reused as the AO/self-shadow slope. This directory contains the controlled
shader-side probe and its capture. The old sweep and its captures were not modified.

## What changed

Only `WGSL_CAUSAL_MATSYNTH_EVAL` in
[crates/foreplay-render/src/rays_house/causal_matsynth.rs](../../../crates/foreplay-render/src/rays_house/causal_matsynth.rs#L1430-L1484)
changed (plus two focused tests in the same file):

- **Kept** the certified Lipschitz bound `lip_s` for the ray-march/intersection logic:
  `gaussian_intersect`'s `gaussian_slope_bound()` gate in
  [gaussian_relief_live.wgsl](../../../crates/foreplay-render/src/rays_house/causal_matsynth/gaussian_relief_live.wgsl#L22-L30)
  is untouched, and the shadow-march step still uses `lip_s` (line 1483). No geometry,
  accepted-pixel, or depth logic changed.
- **Replaced** the heuristic input for AO and the crest horizon with one representation-
  independent local slope: the gradient magnitude of the resolved height jet at the hit.
  Gaussian and HoloPrism both supply `dh_du`/`dh_dv` through `jet` (Gaussian's comes from the
  analytic lobe derivatives, HoloPrism's from the Chebyshev jet), so both modes now see the
  same local measure:
  - `local_slope = max(sqrt(jet.dh_du² + jet.dh_dv²), 1e-4)`
  - `slope_term = local_slope / (local_slope + 2.0)` (was `lip_s / (lip_s + 2.0)`)
  - `crest_slope = depth_def * local_slope * 0.5` (was `depth_def * (lip_s*0.35 + slope_mag*0.15)`)
- **Not changed:** `env_amp` (still HoloPrism `amplitude_m` 0.01296 m vs Gaussian
  `height_bounds_f0` 0.02055 m), the 0.55 / 0.20 AO coefficients, the 0.12/0.32 smoothstep
  width, and the shadow-march iteration count.

Because the measure is shared, the HoloPrism reference capture also shifts slightly versus the
stored baseline (see "Reference drift" below). Both comparisons — against the new HoloPrism
capture and against the stored baseline HoloPrism PNG — are reported.

## Protocol (unchanged from the stored baseline's 24-lobe point)

- 320×240, one `WetBasalt` `MatsynthCausalTile` (`matsynth_bundle().rock_face`), 1.8 m,
  16×16 texels (112.5 mm/texel), one `WorldFieldCell32`, radiative feedback disabled.
- Identical camera (`center + 3.1*normal + 0.24*tangent`, 37° vertical FOV) and light
  (`-(0.57*normal + 0.75*tangent + 0.32*bitangent)`, RGB `[1.0,0.91,0.79]`, intensity 3.4).
- HoloPrism rendered first, temporal history reset, Gaussian fit/render on the same scene.
- Knobs: `FOREPLAY_GAUSSIAN_RELIEF_LOBES=24`, `FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M=0.045`.
- Metrics: ffmpeg 9.0.2 `ssim` / `psnr` on the sRGB PNG pair; full 320×240 and central
  200×140 crop at offset (60,50) (`crop=200:140:60:50`); mean luma over that crop.
- Adapter: Apple M5 (Metal) - Driver: [IntegratedGpu], island seed 5063543852120493643,
  basalt centre (-12.0, 3.8194058, -108.0).

## Results — 24 lobes (primary before/after)

Stored baseline = `docs/design/matsynth-causal-relief-parity-sweep-v1/lobes-24/`.
Fixed = `lobes-24/` in this directory (same capture binary, rebuilt with the shader change).

| metric | stored baseline (old shader) | fixed shader (new pair) | delta |
|---|---:|---:|---:|
| full-frame SSIM | 0.818789 | **0.975739** | +0.156950 |
| full-frame PSNR (dB) | 17.363850 | **36.334252** | +18.970402 |
| central-crop SSIM | 0.740734 | **0.946128** | +0.205394 |
| central-crop PSNR (dB) | 14.689167 | **32.673446** | +17.984279 |
| accepted Gaussian pixels | 42,791 | **42,791** | 0 |
| crop mean luma Holo / Gauss | 131.908 / 81.627 | 132.908 / **130.695** | Gauss +49.068 |
| accepted px with HDR delta > 0.002 | 42,654 | 9,391 | −33,263 |
| shared-depth changed pixels | 42,785 | 42,785 | 0 |
| shared-depth max NDC error | 1.1920929e-7 | 1.1920929e-7 | 0 |
| Gaussian−macro ray distance RMS (m) | 0.012383350 | 0.012383350 | 0 |

Coverage and geometry are bit-for-bit identical to the baseline, so these full-frame and crop
scores are directly coverage-matched (no fallback-population change).

**Against the stored baseline HoloPrism PNG** (new Gaussian vs old, unmodified reference):

| comparison | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) |
|---|---:|---:|---:|---:|
| fixed Gaussian vs stored baseline HoloPrism | 0.975654 | 36.456476 | 0.946318 | 32.854798 |

**Reference drift** (the shared local-slope rule also changes the HoloPrism path slightly):

| comparison | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) |
|---|---:|---:|---:|---:|
| fixed HoloPrism vs stored baseline HoloPrism | 0.998992 | 51.803029 | 0.998286 | 49.924743 |
| fixed Gaussian vs stored baseline Gaussian | 0.833514 | 17.412076 | 0.774471 | 14.812132 |

The new HoloPrism crop mean luma is 132.908 (stored 131.908); the new Gaussian crop mean luma
is 130.695 (stored 81.627). Both new HoloPrism captures (24/48/64 lobes) are byte-identical.

## Fixed-shader lobe budget check (supplementary)

Same capture/protocol, only `FOREPLAY_GAUSSIAN_RELIEF_LOBES` changed. This is the direct check
that the shading no longer inherits the additive Gaussian bound's growth:

| lobes | accepted px | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 42,791 | 0.975739 | 36.334252 | 0.946128 | 32.673446 | 132.908 / 130.695 |
| 48 | 42,742 | 0.981255 | 38.488350 | 0.957183 | 34.506443 | 132.908 / 131.695 |
| 64 | 41,727 | 0.984204 | 40.253891 | 0.965649 | 36.592051 | 132.908 / 131.908 |

The old sweep went 0.818789 → 0.785803 → 0.790006 full-frame SSIM with crop luma dropping
81.6 → 70.6 → 67.9 as the budget rose. With the fix, parity now improves monotonically with
the budget (and the Gaussian luma approaches HoloPrism's). Coverage for 48/64 is identical to
the old sweep's coverage at the same budgets (42,742 and 41,727), again showing geometry was
not touched. 24 lobes remains the primary requested point from the sweep.

## Tests

`CARGO_TARGET_DIR=/tmp/foreplay-relief-bound-target cargo test -p foreplay-render --lib
rays_house::causal_matsynth::tests:: -- --nocapture` → **4 passed, 0 failed** (2 existing + 2 new).

New tests in [causal_matsynth.rs](../../../crates/foreplay-render/src/rays_house/causal_matsynth.rs#L2598-L2732):

1. `causal_matsynth_eval_shaders_validate_with_and_without_gaussian_relief` — builds the exact
   HoloPrism-only and Gaussian shader assemblies used by the compute pipelines and runs Naga
   parse + full validation on both. (Validation requests `SHADER_FLOAT16_IN_FLOAT32`, which
   the shared prelude's `unpack2x16float` needs and wgpu enables for the pipeline.)
2. `local_slope_heuristic_is_budget_flat_while_the_certified_bound_grows` — dense (32×32)
   CPU check on a `procedural_stone_fissures` tile: the old bound slope-term grows
   0.71749 → 0.81364 → 0.83896 with 24 → 48 → 64 lobes, while the new local-slope mean term
   stays 0.06736 → 0.07011 → 0.07205 (≤ 1.25× spread); every sampled gradient is within the
   certified bound; local slope stays within 3× of the HoloPrism jet's mean 0.08299
   (HoloPrism local term 0.03945, bound term 0.09031). Full test output is in
   [tests_causal_matsynth.log](tests_causal_matsynth.log).

These numbers are from the procedural stone test tile, not the WetBasalt capture tile; see the
capture receipt for the WetBasalt bounds (still 2.5682456 / 0.1598521).

## Reproduce

```sh
# build + capture 24 lobes + recompute all metrics in this directory
CARGO_TARGET_DIR=/tmp/foreplay-relief-bound-target \
  bash docs/design/matsynth-causal-relief-parity-fix-v1/run_fix.sh

# equivalent single capture
CARGO_TARGET_DIR=/tmp/foreplay-relief-bound-target \
FOREPLAY_GAUSSIAN_RELIEF_LOBES=24 \
FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M=0.045 \
  cargo run -p foreplay-player --bin fernbank_island -- \
    --rt-gaussian-relief docs/design/matsynth-causal-relief-parity-fix-v1/lobes-24

python3 docs/design/matsynth-causal-relief-parity-fix-v1/measure_fix.py \
  docs/design/matsynth-causal-relief-parity-fix-v1

# focused tests
CARGO_TARGET_DIR=/tmp/foreplay-relief-bound-target \
  cargo test -p foreplay-render --lib rays_house::causal_matsynth::tests:: -- --nocapture
```

`measure_fix.py` writes [fix_metrics.json](fix_metrics.json): both metric pairs, the stored
baseline receipt, SHA-256s of all artifacts, ffmpeg commands, and the fixed 24/48/64 lobe check.

## Remaining gap (honest)

- **Not parity.** After the fix: full-frame SSIM 0.975739 / PSNR 36.33 dB, central-crop SSIM
  0.946128 / PSNR 32.67 dB, vs HoloPrism under the same fixed shader. The crop gap (0.054 SSIM)
  is still visible.
- The remaining difference is now the height field itself, not the AO/shadow slope heuristic:
  the sweep's `fit_diagnostics` are unchanged (dense Gaussian-vs-HoloPrism height RMS 4.414 mm,
  dense slope RMS 0.0809 per UV at 24 lobes; fit target is the 16×16 texel-node field rather
  than HoloPrism's band-limited 4×4 Chebyshev field, and the sigma grid is limited).
- `env_amp` is still representation-dependent (Gaussian 0.02055 m vs HoloPrism 0.01296 m), so
  `depth_def` differs between modes. Gaussian crop luma is 130.695 vs HoloPrism 132.908
  (was 81.627): a small residual darkening remains. Unifying/clamping `env_amp` is the next
  obvious probe, outside this fix.
- The shadow-march step still uses the conservative `lip_s` (intentional: it is not certified
  intersection, but the bound is what prevents skipping occluders); this can leave a residual
  difference in shadow reach between the two modes.
- One 320×240 capture, one basalt tile at 112.5 mm/texel, one camera and one light; not a
  hero-trim or general-material proof.
- The shared measure was applied to both modes, so HoloPrism drifted slightly from the stored
  baseline (SSIM 0.998992 vs stored Holo). The fixed Gaussian-vs-stored-Holo comparison
  (SSIM 0.975654) is reported above as a check that the gain is not an artifact of moving the
  reference.

## Artifacts

- [lobes-24/](lobes-24/): primary fixed capture — `fernbank_holoprism.{png,hdr}`,
  `fernbank_gaussian.{png,hdr}`, `fernbank_gaussian_depth_delta.png`,
  `gaussian_relief_receipt.json`, `stdout.log`, `stderr.log`
- [lobes-48/](lobes-48/), [lobes-64/](lobes-64/): fixed-shader budget check captures
- [fix_metrics.json](fix_metrics.json): all metrics, hashes, ffmpeg commands, receipts
- [measure_fix.py](measure_fix.py), [run_fix.sh](run_fix.sh): measurement + reproduction
- [tests_causal_matsynth.log](tests_causal_matsynth.log): focused test output
- [manifest.json](manifest.json): rolled-up record
