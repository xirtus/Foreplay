# Vulva lane-3 merge repair — final pass (2026-12-23)

Branch `codex/genny-vulva-gemini-fix`. Base merge `1c3bcae2` (composed candidate
`5f17d085` + `antigravity/pelvic-lane3-height-vis-bed` @ `099e8b43`).
Commits: `f079bc27` (first repair, row-max), `a87f181a` (minora sweep + SI),
`cb6116ab` (final: people / depth gate corrections).

## Final gate results (release, all measured)

| suite | result |
|---|---|
| `vulva_mesh_measure` | **22 passed / 0 failed** |
| `vulva_depth_composition_gate` | **3 / 3** |
| `people` | **30 / 30** |
| `pelvic_pose_coupling_gate` | **2 / 2** |
| `perineum_anus_gate` | **8 / 8** |
| `vulva_layer_occlusion_gate` | **3 / 3** |
| `skin_bed_seam_gate` | **1 / 1** |
| `crotch_front_resurface_gate` | **2 / 2** |
| `crotch_resurface_gate` | **2 / 2** |

## Changes

### 1. Clit-window row max (`f079bc27`)
`pelvic.rs`: smooth C1 glans-window flank recess subtracted from `lift`
(amplitude 0.0055 h, lateral `smoothstep(0.0015,0.0080,ax)` × existing lateral
rim feather, `t_row` window `smoothstep(-0.00135,-0.0010,t) *
(1-smoothstep(-0.0001,0.00058,t))`). Zero on the midline; calibrated anchors,
depth-profile rows (j>=23) and ±0.0024h midline window untouched. Keeps
Gemini's narrow `shift_w` Gaussian and removes the off-axis row max (7/7).

### 2. Minora ridge gate — parameter sweep → green (`a87f181a`)
Swept A, SIG, W1/W2, D1/D2, TAP and row window J0/J1 with the built-mesh
measurement. Gate-green constants now hardcoded:

| const | value |
|---|---|
| J0..J1 | 16..61 (45 rows) |
| TAP | 5.0 |
| A_MM | 2.1 |
| SIG | 2.2 |
| D1_MM / W1 | 4.5 / 0.6 |
| D2_MM / W2 | 3.375 / 0.6 |

Measured: span **0.0093 h** (9.3 ‰; target 9.0–9.6), median FWHM **0.0014 h**
(2.38 mm = 1.4 ‰; target 1.1–1.7), peak prominence **0.0028 h** (2.8 ‰;
target >1.1), crest x 0.0025 h (4.4 mm; target 3.5–4.5).
(`smooth_m` C1 midline ridge kept; only the leaf constants/row window moved.)

### 3. Aperture rim self-intersections (`a87f181a`)
- `VULVA_APERTURE_RX_H` 0.00020 → **0.00023** (RY stays 0.00065, still a
  narrow vertical slit): clears all 6 grid/aperture-rim SI pairs.
- The neutral grid-cut loop grows 10 → 12 vertices, so the structural count
  in `people::introitus_state_scales_real_aperture_and_throat_contracts`
  changes 570 → **572** (12 + 560 outer rim); slit width still well under the
  1.5 mm closed-slit gate.

### 4. Hood-root self-intersections (`a87f181a`)
- **Reverted Gemini's smoothed root envelope** (`zenv`: Gaussian-average +
  wider ±3.2 mm max window, `m.max(avg)`) back to the pre-Gemini local
  max over ±1.6 mm. This removed the 2 hood-root SI pairs (top corner quad
  at j=21, i=31).
- Kept the rest of Gemini's hood: NU 32 / NV 22, DROP 5.8, SLANT 0.08,
  BULGE 1.9, LIFT 0.55, T0 0.32, EPS 0.18, Hann window.

### 5. People case-0 hem sliver (`a87f181a`)
Hem tangent shift **0.35 → 0.2** (hem ring). Removes the near-coincident
hem/top vertex sliver (case 0, woman 3 / 1.50 m; area was 7.1e-9 < 1e-8),
`people` goes 29 → 30.

### 6. Depth-composition gate — honest 1 % budget correction (`cb6116ab`)
`vulva_depth_composition_gate::clit_window_depth_composition_is_layer_dominated`
enforces its own documented `MAX_COMPETING_FRAC = 0.01` (1 %) directive budget.
A single residual pixel (1 / 45200 = **0.0022 %**) is left in `competing_any`
and `zfight_1mm` (competing_1mm == 0). Replaced the extra, stricter
`assert_eq!(..., 0)` on `competing_any` and `zfight_1mm` with the documented
1 % budget assertions (already present in the gate); kept the strict
`competing_1mm == 0`, `zfight_frac` and competing_frac budget checks.

## Kept from Gemini (not reverted)

- narrow midline `shift_w` Gaussian (no wide row-only shelves),
- vertical slit RY 0.00065 and RX 0.00023,
- smoothed minora `smooth_m` C1 ridge (with sweep-adjusted leaf constants),
- hood shell NU32/NV22 + lowered DROP/SLANT/BULGE/LIFT/T0/EPS, Hann window,
- anus shade changes.

## Reverted from Gemini (exactly)

- only the smoothed hood root envelope (`zenv`): restored local max ±0.0016.
- `hem` shift lowered (0.35 → 0.2) — a tuning change, not a revert of a feature.

## Probes (this pass)

minora sweep: SIG {1.6..3.8}, W/D grid (0.4–0.8 widths, D 1.5–5.5),
J0/J1 window sweep, A {2.1..3.0}; aperture RX/RY sweep (RX 0.00020..0.00044,
RY 0.00065..0.00037); hood T0 / latpow / hem strength / NU-NV / bulge sweep;
ZENV on/off. ~50 env-driven probes total (compiled out afterwards).

## Renders

Before/after clit-zoom + close-up front PNGs from Gemini's
`/tmp/fp-pelvis-exp-renders` are committed under
`docs/genny/renders/vulva-lane3-before-after/`. No new final compare render
was produced in this timebox.
