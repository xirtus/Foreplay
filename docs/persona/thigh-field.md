# Tina · thighs — field-only upper-thigh soft tissue

Status: 2026-12-21. Fourth TissueLab body option: **Tina · thighs**. It uses the
Phase 4 squishy field on two authored upper-thigh skin sites and **no
tetrahedral cage** (0 tets, 0 solver instances). The body skin itself is the
deformed surface; `Bounce` and `Run` drive the two damped jiggle modes. Whole
Tina body context, clothing and the existing breast/glute views are unchanged.

Related: [squishy field design](squishy-field.md) · [squishy physics master plan](squishy-physics-master-plan.md) ·
[`prove_thighs_lab.cjs`](../../scripts/review/tissue_lab_web/prove_thighs_lab.cjs) ·
[`thigh-lab-proof.json`](tissue-review-media/thigh-lab-proof.json) ·
[`thigh-sites.js`](../../scripts/review/tissue_lab_web/thigh-sites.js).

## What was added

| file | change |
| --- | --- |
| `scripts/review/tissue_lab_web/thigh-sites.js` | new: seeds, geodesic sleeve masks, thickness map, field adapter, descriptor |
| `scripts/review/tissue_lab_web/squishy-field.js` | added `jiggleDirection` (world-space sag/bounce mode) + `addJiggleAcceleration(a, dt)`; default normal path untouched |
| `scripts/review/tissue_lab_web/main.js` | `Tina · thighs` body, field-only branch in `buildParts`/`advance`/`resetSimulation`/`recordTick`/`refreshPositions`, Bounce + Run |
| `scripts/review/static/tissue-lab.js` | rebuilt bundle (Three.js + the above) |
| `scripts/review/tissue_lab_web/prove_thighs_lab.cjs` | new headless live proof, **19 checks** |
| `scripts/review/tissue_lab_web/measure-squishy-field.mjs` | unchanged Phase 4 harness — **17/17 gates** still pass, same digest |
| `docs/persona/tissue-review-media/thigh-lab-proof.json` | live receipt |
| `docs/persona/tissue-review-media/jiggle-lab-tina-thighs-*.png` | rest, Bounce peak, Run peak, rest-vs-peak difference |

This work is **rebased on the live main.js of 01:12 CT**, which already added
the concurrent Tina Run / Swing / anchor-motion changes. `cages.js` therefore
needs no edit (the Run motion already exists); the rebased panel keeps the
live breast/glute Run and Swing behaviour and adds the thighs-only allowed
motion set (`bounce`, `run`). The existing `prove_live_lab.cjs` (latest live
version) was re-run on the rebased copy and passes all its checks.

## Body mask (found from geometry, not hand-picked vertices)

`findThighSeeds(positions)` scans body vertices in the upper-thigh band
(`y 0.69..0.78`, side `x 0.03..0.16`, `z > 0.02`) and takes the frontmost point
near `y = 0.73`, cross-section `x = 0.085` for each side (`x > 0` is left, the
same convention as `breast_left`).

- left seed vertex **20666**, centre `[0.08093, 0.73604, 0.07705]`
- right seed vertex **4499**, centre `[-0.08095, 0.73602, 0.07703]`
- left/right are symmetric to <0.001 cm².

Each site is a geodesic sleeve (Dijkstra over body edges) around that seed:

```
d < maskRadiusM = 0.24 m
yBottomM 0.50 < y < yTopM 0.835    (fade 0.035 m at each end; excludes glute/hip and knee)
side*x > medialGateM 0.005          (fade 0.020 m; excludes the crotch/other leg)
weight = smoothstep((0.24 - d)/0.07) * smoothstep((0.835 - y)/0.035)
       * smoothstep((y - 0.50)/0.035) * smoothstep((side*x - 0.005)/0.020)
```

`weights` in the descriptor is that `weight` (also the jiggle mask) so every
site seam (geodesic, top, bottom, medial) is zero. The mask volume is 0, depth
0, flex 0, bulge 0 — this view uses the jiggle mode only.

Measured per side (Node descriptor / live initial):

| quantity | left | right |
| --- | ---: | ---: |
| mask vertices | 487 | 487 |
| mask triangles | 883 | 883 |
| mask area | 744.22 cm² | 744.19 cm² |
| rest y range | 0.5110 .. 0.8346 | 0.5110 .. 0.8346 |
| thickness (skin→slice centreline) | 38.94 .. 112.14 mm (mean 68.83) | 38.94 .. 112.14 mm (mean 68.87) |
| r_eff = 0.24·(t/0.04)^0.5 | 236.8 .. 401.8 mm (mean 312.7) | 236.8 .. 401.9 mm (mean 312.8) |
| softness / frequency / damping | 1.0 / 1.8 Hz / 0.22 | 1.0 / 1.8 Hz / 0.22 |

Totals: **974 mask vertices**, **1,488.4 cm²** skin, 1,122 affected vertices and
2,050 affected skin triangles for normal updates. Body mesh is 32,334 verts,
60,816 tris. A whole upper-thigh sleeve is covered on both legs, from the hip
fade to just above the knee (front, sides and back; z up to back -0.07 m).
The thickness is an **estimate**: the centreline is the per-y centroid of the
same-side thigh vertices, so `thickness` is skin-to-centreline depth, clamped
0.02..0.12 m and smoothed twice over the mask. It is not a bone ray-cast.

## Gameplay descriptor

`buildThighDescriptors({positions, indices})` returns two plain objects. The
contract fields are exactly:

```js
{
  mask:      Uint32Array,   // body-skin vertex ids (487 per side)
  weights:   Float32Array,  // 0..1 authored softness/jiggle mask
  thickness: Float32Array,  // metres, skin-to-centreline estimate per vertex
  softness:  1.0,           // 0..1; scales the external drive (1 = softest)
  frequency: 1.8,           // Hz; damped jiggle oscillator
  damping:   0.22,          // damping ratio zeta
  // plus adapter/diagnostics:
  id, side, center, seed, radiusM, thicknessRefM, thicknessExponent,
  geodesicDistance, area, normals, maxJiggleM, maxDisplacementM,
  jiggleDirection, maskAreaCm2, maskVertexCount, maskTriangleCount,
  thicknessMinM, thicknessMeanM, thicknessMaxM,
  rEffMinM, rEffMeanM, rEffMaxM, yMinM, yMaxM
}
```

`thighDescriptorSummary(descriptor)` returns the serialisable subset (no
typed arrays). A future gameplay API can store those six fields and rebuild a
`SquishySite` via `createThighField({descriptors, indices, vertexCount})`;
`buildThighField({positions, indices})` does both in one call. The lab stores
the two descriptors on `lab.thighField.descriptors`.

## Field adapter and drive

Each descriptor becomes a `SquishySite` with:

- `jiggleMask = weights` (the authored seam-safe mask);
- `jiggleDirection = [0, 1, 0]` — the mode is a **vertical world-space sag /
  bounce** of the sleeve, not a normal bulge. Dent/bulge/flex remain normal
  offsets (all zero here);
- `frequencyHz = 1.8` and `dampingRatio = 0.22` from the descriptor (the lab's
  Rate slider drives both the oscillator and the forcing frequency);
- `maxJiggleM = 0.015` (hard mode cap) and `maxDisplacementM = 0.03`;
- `memoryTimeS = 0`, no plastic dent.

The lab's Bounce/Run driver is the field counterpart of `tet_impulse`:
`site.addJiggleAcceleration(a, DT)` adds `a·DT` to the mode velocity each 120 Hz
tick (bypasses the base-motion hysteresis gate on purpose). For Bounce both
sites get the same phase; for **Run** the right site gets the opposite sign,
so the legs alternate. At Motion level 30 / 1.8 Hz the acceleration is
**0.6 m/s²** (`THIGH_DRIVE_ACCEL`); level scales linearly 0..30. The driver
also scales the resonant acceleration by `(frequency / 1.8)²` because the live
Run action switches the shared Rate to its 2.8 steps/s cadence: the thigh mode
keeps the same 10.66 mm peak at 2.8 Hz. This is a forced damped oscillator with
the external acceleration sinusoidal at the oscillator frequency.

`SquishySite.step` integrates the mode closed-form for the 1/120 s dt and
applies `q · weights_i · falloff_i` along `jiggleDirection` (plus the zero
dent/flex/bulge normal term). The vertical offset is bounded and finite. The
lab then writes `rest + field.delta` for the 974 mask vertices into the body
position attribute, recomputes normals only for the 2,050 affected triangles,
and reports `latest.lag = peak skin displacement`, `volume/worstTet = —`,
`rollbacks = 0`.

The field is additive after the rest/Tina skin, so nothing from this view is
fed back into a tetra solver (there is none). The rest of the lab keeps its
tetra flow untouched.

## Measured live numbers (headless Chromium, 1440×1100, 120 Hz)

Full receipt: [`thigh-lab-proof.json`](tissue-review-media/thigh-lab-proof.json)
(19/19 checks). The live proof pauses the rAF loop and drives the same
`advance()` / `refreshPositions()` calls.

### Bounce, default level 30 / 1.8 Hz (6 s, 720 ticks)

| quantity | value |
| --- | ---: |
| peak \|displacement\| (both sites, same phase) | **10.66 mm** |
| mean displacement over 974 mask verts at the peak tick | **4.73 mm** |
| mask verts ≥ 0.5 mm at peak | **792 / 974 = 81.3 %** |
| mask area moving ≥ 0.5 mm at peak | **1,352.5 cm²** of 1,488.4 |
| per side peak / moved | 10.66 mm each; 396 verts each; 676.2 cm² each |
| left/right mode correlation | +1.000 (in phase) |
| clamped vertices / rollbacks | 0 / 0 |
| peak tick (reproducible) | 600 |

### Run

The live Run action (shared with the breast/glute Run) snaps the Rate to
**2.8 steps/s** and sets the right site's drive negative. The frequency-squared
thigh drive keeps the resonant amplitude at **10.66 mm** (measured peak tick
450 after reset); 792/974 verts are ≥ 0.5 mm, and the left/right mode
correlation is **−1.000** (legs alternate); per-side peak still 10.66 mm.
0 clamped, 0 rollbacks. There is no foot-strike transient model yet — it is
the alternating sinusoidal forced mode. The ring-down below is measured after
restoring the authored 1.8 Hz Rate.

### Ring-down / half-life / rebounds

After 5 s of Bounce at level 30, the drive is stopped (amplitude 0 without
resetting the field). The positive peaks of the left mode (mm):

| t (s) | 0.275 | 0.850 | 1.417 | 1.983 | 2.558 | 3.125 | 3.692 | 4.267 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q (mm) | 5.2485 | 1.2712 | 0.3085 | 0.0748 | 0.0181 | 0.0044 | 0.0011 | 0.0003 |

- fitted envelope rate **2.4823 /s** vs `ζω = 0.22·2π·1.8 = 2.4881 /s`;
- amplitude **half-life 0.2811 s** vs `ln2/(ζω) = 0.2786 s` (gate <12 %);
- measured damped frequency **1.7518 Hz** vs `f√(1-ζ²) = 1.7559 Hz`;
- **2 rebounds ≥ 10 %** of the first ring peak and **4 ≥ 1 %** within the
  measured window (0.275, 0.85, 1.417, 1.983 s);
- 0 non-finite values.

### Thickness response sweep

On the real body descriptors, rebuilding with `thicknessRefM` = 0.02 / 0.04 /
0.08 (the thickness map itself unchanged) sweeps the response radius and
therefore the live moving footprint:

| thicknessRefM | mean r_eff | moved verts at peak | moved area |
| ---: | ---: | ---: | ---: |
| 0.02 | 434.9 mm | 850 / 974 | 1,424.9 cm² |
| 0.04 (default) | 312.7 mm | 792 / 974 | 1,352.5 cm² |
| 0.08 | 221.1 mm | 610 / 974 | 1,086.0 cm² |

Peak stays 10.66 mm in all three (the mode amplitude is capped by the mask
centre) while the spread grows with r_eff. Monotone.

### Finite / rollback / existing proofs

- 0 non-finite body position/normal/delta values and mode state after the
  scenario; 0 clamped vertices; 0 rollbacks (`state.rollbacks` and
  `latest.rollbacks`).
- Phase 4 Node harness re-run after the `jiggleDirection` addition:
  **17/17 gates**, same determinism digest `44b14624`. The default normal path
  was kept byte-for-byte.
- Existing `prove_live_lab.cjs` re-run on the built copy: **66/66 checks** pass
  (all previous breast/glute/block numbers unchanged).
- Build: `node build.mjs` produced a 584.2 kB bundle (live-rebased base
  579.0 kB); descriptor build at Tina load measured ~22 ms in the
  browser (the Node builder measured ~60 ms), a one-time cost.

## Screenshots

- [`jiggle-lab-tina-thighs-rest.png`](tissue-review-media/jiggle-lab-tina-thighs-rest.png) — rest.
- [`jiggle-lab-tina-thighs-bounce-peak.png`](tissue-review-media/jiggle-lab-tina-thighs-bounce-peak.png) — Bounce at tick 600, peak 10.66 mm.
- [`jiggle-lab-tina-thighs-run-peak.png`](tissue-review-media/jiggle-lab-tina-thighs-run-peak.png) — Run at its peak.
- [`jiggle-lab-tina-thighs-bounce-diff.png`](tissue-review-media/jiggle-lab-tina-thighs-bounce-diff.png) — canvas pixel difference rest→Bounce peak: 2,993 changed pixels over both thighs, bbox `[308,124,635,388]` (the whole sleeve area, not a point).
- [`jiggle-lab-tina-thighs-bounce.gif`](tissue-review-media/jiggle-lab-tina-thighs-bounce.gif) — two full 1.8 Hz cycles, 33 frames stride 4 ticks (optional motion view).
- [`jiggle-lab-tina-thighs-bounce-evidence.png`](tissue-review-media/jiggle-lab-tina-thighs-bounce-evidence.png) — labelled board: rest / peak / diff + measured numbers.

The stills are stage captures (926×520) from the live lab. Since the visible
mode is a vertical shear, the difference image is the unambiguous "whole
thigh mass moves" evidence; the peak screenshot on its own is intentionally a
natural pose, not an exaggerated diagnostic.

## Caveats / next

- **Field-only by design.** No tetra cage, no pressure/volume; `Vol. drift` and
  `Worst tet` are `—`. The vertical shear mode is a skin-field approximation
  of a thigh mass wobble, not bulk deformation of the leg's interior. If a
  future Phase 2 thigh cage is added, turn this field off or drive it from a
  fraction of the cage contact like the stomach site.
- **Thickness is a slice-centroid proxy**, not a bone ray-cast; no skeleton in
  the body bundle. `radiusM 0.24 / thicknessRef 0.04 / exponent 0.5` is a
  calibration. The top y gate 0.835 deliberately cuts off the glute/hip; the
  glute whole-skin masks do not overlap the thigh sets (0 shared vertices,
  0 shared affected triangles).
- **Run is an alternating forced sinusoid** at the Rate slider (1.8 Hz default),
  not a treadmill/gait solver; it has no foot-strike impulse, phase reset, or
  travel. The hysteresis motion-gated `observeMotion` path remains available
  for a base-motion sensor but the thighs driver intentionally adds the mode
  acceleration directly.
- The seed search, mask gates and thickness bins are calibrated for this MC
  Tina body mesh; another body needs its own authored descriptors.
- Softness is a descriptor field (1.0) and multiplies the drive; the lab does
  not expose a separate softness slider. Rate / Motion level are the shared
  sliders; the Frequency slider also changes the oscillator frequency.
- No authored native profile field yet; the JS descriptor + `thigh-sites.js`
  is the reference for a future Rust implementation.
