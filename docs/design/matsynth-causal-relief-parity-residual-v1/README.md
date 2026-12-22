# MatSynth causal relief parity residual v1 (Wave D / G1b) — env_amp + shadow-step probe

**Date:** 2026-12-21
**Mode:** ENGINE R&D
**State:** measurement only. No further shader change adopted. The residual is **not**
explained by `env_amp`/`depth_def` scale or by the shadow-march step; both were swept at
unchanged coverage and moved full-frame SSIM by at most **+0.000012**. The tree still
contains temporary probe instrumentation (see "Unfinished / WIP" at the bottom).

Prior work: [Wave C fix](../matsynth-causal-relief-parity-fix-v1/README.md)
(full SSIM 0.975739 / crop 0.946128 at 24 lobes), [original sweep](../matsynth-causal-relief-parity-sweep-v1/README.md).

## Protocol

Unchanged from Wave C: 320x240, one `WetBasalt` `MatsynthCausalTile`
(`matsynth_bundle().rock_face`), 1.8 m, 16x16 texels, height amplitude 0.045 m,
24 lobes, identical camera/light, HoloPrism rendered first, temporal history reset.
HoloPrism renders the new Holo capture; Gaussian uses the fitted lobes.
Metrics: ffmpeg 9.0.2 `ssim` / `psnr` on the sRGB PNG pair, full 320x240 and
central crop `200:140:60:50`, crop mean luma; `measure_residual.py` reproduces them.
Adapter: Apple M5 (Metal), island seed 5063543852120493643, basalt centre
(-12.0, 3.8194058, -108.0).

Baseline sanity: `preflight-lobes-24/` (unchanged Wave C source) is byte-identical to
`../matsynth-causal-relief-parity-fix-v1/lobes-24/` (PNG SHA-256 of both Holo and
Gaussian match) and reproduces 0.975739 / 36.334252 / 0.946128 / 32.673446.

### Probe mechanism (temporary)

The unused `counts.w` uniform lane carries a probe selector read once from
`FOREPLAY_RELIEF_RESIDUAL_PROBE` (`relief_residual_probe_variant()` in
`causal_matsynth.rs`). Default 0 (or unset) is exactly the Wave C shader path.
`probe-00/` confirms that: its PNG SHA-256s equal `preflight-lobes-24/`.

Measured probe encoding (bits): `env_mode = bits 0..2`, `local_step_mode = bits 3..5`.
`env_mode`: 0 = original (Gaussian = max |authored height bound| 0.02054567 m, Holo =
0.012960679 m); 1 = shared authored max |bound| (0.02054567) for both; 2 = shared Holo
Chebyshev coefficient amplitude (0.012960679) for both; 3 = depth_def linear over the
authored `[h_min, h_max]` for both: `(h_max - h)/(h_max - h_min)`.
`local_step_mode`: 0 = original `lip_s` step; 1/2/3 = march step denominator uses
`1.0x / 1.5x / 2.0x` the local gradient magnitude of the sample jet
(`sample_jet.dh_du/dv`) instead of `lip_s`. `gaussian_intersect` and the certified
intersection path were not touched.

## Results — 24 lobes, all probes

All probes: `accepted_pixels = 42,791`, `shared_depth_changed_pixels = 42,785`,
`shared_depth_max_ndc_error = 1.1920929e-7`,
`gaussian_minus_macro_ray_distance_rms_m = 0.012383350292239517` (identical to the
baseline; receipts compared programmatically).

| capture (probe) | changed vs Wave C | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |
|---|---|---:|---:|---:|---:|---:|
| preflight / probe-00 (baseline) | — | 0.975739 | 36.334252 | 0.946128 | 32.673446 | 132.908 / 130.695 |
| probe-01 env_amp shared authored 0.02055 | both modes | 0.975749 | 36.324271 | 0.946151 | 32.663682 | 132.908 / 130.695 |
| probe-02 env_amp shared Holo 0.01296 | both modes | 0.975720 | 36.304675 | 0.946025 | 32.639813 | 132.908 / 130.695 |
| probe-03 depth_def over authored [h_min,h_max] | both modes | 0.975751 | 36.340429 | 0.946147 | 32.682605 | 132.908 / 130.695 |
| probe-08 local-slope step 1.0x | env original | 0.975739 | 36.334252 | 0.946128 | 32.673446 | 132.908 / 130.695 |
| probe-16 local-slope step 1.5x | env original | 0.975739 | 36.334252 | 0.946128 | 32.673446 | 132.908 / 130.695 |
| probe-24 local-slope step 2.0x | env original | 0.975739 | 36.334252 | 0.946128 | 32.673446 | 132.908 / 130.695 |
| probe-09 local-slope 1.0x + env_amp shared authored | both | 0.975749 | 36.324271 | 0.946151 | 32.663682 | 132.908 / 130.695 |
| probe-17 local-slope 1.5x + env_amp shared authored | both | 0.975749 | 36.324271 | 0.946151 | 32.663682 | 132.908 / 130.695 |
| probe-25 local-slope 2.0x + env_amp shared authored | both | 0.975749 | 36.324271 | 0.946151 | 32.663682 | 132.908 / 130.695 |

Probe 08/16/24 PNGs are **byte-identical** to probe-00 (both Holo and Gaussian), and
probe 09/17/25 are byte-identical to probe-01: on this scene the shadow-march step
produces no pixel change at all. The local-slope step is therefore ruled out as the
residual cause here (and is not a certified replacement for `lip_s`).

Against the **stored pre-Wave-C Holo baseline** (`.. /matsynth-causal-relief-parity-sweep-v1/lobes-24`)
the Wave C Gaussian scored 0.975654 / 36.456476 / 0.946318 / 32.854798. Probe-03
(authored-range depth_def) scores 0.975655 / 36.477844 / 0.946318 / 32.881766 and
probe-01 0.975655 / 36.456173 / 0.946318 / 32.854798 — i.e. the whole movement is
within the last printed digit. Against the fixed Wave C Holo PNG, probe-03 Gaussian
is 0.975733 / 36.362757 / 0.946134 / 32.706174 vs baseline 0.975739 / 36.334252 /
0.946128 / 32.673446: the paired gap is essentially unchanged.

## Conclusion (honest parity status)

- **Not parity.** 24-lobe full-frame SSIM stays ~0.97575 (crop ~0.94615), vs Wave C
  0.975739 / 0.946128. The best probe (`probe-03`, authored-range depth_def) gains
  0.000012 full-frame / 0.000019 crop SSIM and +0.0062 / +0.0092 dB. That is not a
  meaningful or justified shader change, so **no change is adopted**.
- **`env_amp` / depth definition is not the driver.** Sharing the envelope either way
  (0.02055 or 0.01296 m for both modes) or using the authored min/max range moves the
  score by <= 1.2e-5 SSIM. The two original values are different definitions (authored
  height extent vs HoloPrism's largest Chebyshev coefficient), but equalizing them does
  not close the gap.
- **Shadow-march step is not the driver** on this capture: replacing the conservative
  `lip_s` step with a local-slope step (1x/1.5x/2x) yields byte-identical output
  (and should not replace the certified bound in production anyway).
- Remaining support for the fit-residual explanation is unchanged from Wave C:
  dense fit-vs-HoloPrism height RMS 4.414 mm, slope RMS 0.0809 m/m at 24 lobes, dense
  HoloPrism-vs-texel-bilinear height RMS 3.670 mm (receipt `fit_diagnostics`). The
  residual image difference is localized to shadow/horizon shapes around the central
  relief feature.

## Artifacts

- `preflight-lobes-24/`, `probe-00/` ... `probe-25/`: captured pairs, `.hdr`, depth
  delta, receipt, stdout/stderr logs (see table for the probe meanings).
- `measure_residual.py`: ffmpeg measurement script (full/crop SSIM/PSNR + luma,
  paired Holo, Gaussian-vs-stored-Holo and Gaussian-vs-Wave-C-Holo comparisons).
- `residual_metrics.json`: all measured metrics, receipts, hashes, ffmpeg commands.

## Cleanup and post-restore verification

The probe instrumentation has been **removed**:

- `crates/foreplay-render/src/rays_house/causal_matsynth.rs` is restored byte-identical
  to the Wave C commit `55576bf` (`git diff 55576bf -- <file>` is empty): no
  `FOREPLAY_RELIEF_RESIDUAL_PROBE`, no `counts.w` probe, no extra `env_mode` /
  `local_step_mode` / extended shading branches; only the Wave C shared-local-slope
  fix and its four tests remain. (`counts.w` is `0` again in the uniform.)
- `CARGO_TARGET_DIR=/tmp/foreplay-relief-residual-target cargo test -p foreplay-render
  --lib --locked -- rays_house::causal_matsynth::tests::` → **4 passed, 0 failed,
  0 ignored; 650 filtered out** (log: [tests_restored.log](tests_restored.log)).
- The player binary was rebuilt from the restored source and 24/48/64-lobe captures
  were written to `restored-lobes-24/`, `restored-lobes-48/`, `restored-lobes-64/`.
  Every `fernbank_holoprism.png`, `fernbank_gaussian.png`,
  `fernbank_gaussian_depth_delta.png` and `gaussian_relief_receipt.json` is
  **byte-identical** to `../matsynth-causal-relief-parity-fix-v1/lobes-{24,48,64}/`.
  24-lobe metrics reproduce 0.975739 / 36.334252 / 0.946128 / 32.673446, accepted
  42,791, shared depth NDC error 1.1920929e-7.

Remaining notes: the probe capture directories, `measure_residual.py` and
`residual_metrics.json` are kept as the experiment evidence. The extended diagnostic
modes that were added for a second build (shade-mode, crest/AO coefficient sweep,
shared texel-source) were never captured and their code was removed with the restore.
No shader change was adopted; no manifest.json was generated.
