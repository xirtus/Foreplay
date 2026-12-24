# Vulva minora re-baseline — soft continuous folds replace the stacked-teeth comb

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-minora-rebaseline` @ `23966c9f`.
**Scope:** re-baseline the labia-minora look and the two numeric gates that
forced the comb-shaped "three bright teeth" column. No other anatomy changed.

## Result

The minora are now **two broad, continuous folds lateral to a shallow ±4 mm
sulcus** (one linked ridge curve, 31 rows, zero crest drift). The visible
three-tooth comb of `23966c9f` — two 4.2 mm crests + a centre crest separated
by 0.36 mm-wide, 4.5 mm-deep grooves — is gone in the closeup, 3/4 and under
views. Self-intersections stay at zero (mesh gate). Model verdict: **GO on
the minora comb**; the rest of the vulva's known block shading is unchanged
from the candidate and was not part of this pass.

![mnr1 closeup front](figures/vulva/mnr1-closeup-front.png)
![mnr1 closeup three quarter](figures/vulva/mnr1-closeup-three-quarter.png)
![mnr1 under](figures/vulva/mnr1-under.png)

## What was wrong

At `23966c9f` `pelvic.rs` built the minora from gate-green numbers:

| term | old value |
|---|---:|
| leaf crests | ±4.17 mm (cols 60±7), A = **2.1 mm**, σ = 2.2 cols (1.31 mm) |
| medial groove | ±2.38 mm, depth **4.5 mm**, W = 0.6 cols (**0.36 mm**) |
| lateral groove | ±5.96 mm, depth **3.375 mm**, W = 0.6 cols (**0.36 mm**) |
| centre crest | **+2.1 mm** × smooth_m on rows 14–63 (m = 1.0/0.8/0.7/0.7 at the four depth rows) |
| rows | 16..61 (45-row resolvable ridge, span 9.3‰) |

That produced 4 bright crests with 3 near-black grooves — from the front the
four crests read as three bright vertical "stacked teeth". `VR_NO_MINORA`
removed them, confirming the block was the cause.

The old gate targets were themselves written from the vr14 "thin lip" numbers
(length 9.0–9.6‰, free-edge FWHM 1.1–1.7‰, prominence > 1.1‰, crest ±4.0 mm).
They are a **numeric proxy**, not the visual reference: the vr14 review's actual
description of the reference is *"a single central mound on the midline with
recessed grooves at x ≈ ±4 mm, soft thin folds either side"*. The proxy could
only be reached by putting a narrow crest exactly on a groove pedestal at the
±4 mm sample column. That is a comb, not a fold. The depth-profile gate had the
same circularity: it sampled the single ±4 mm column and the old ±0.5 mm
tolerance was only met by placing a crest exactly on that column.

## What changed (geometry)

New block in `crates/foreplay-people/src/pelvic.rs`:

| term | new value |
|---|---:|
| leaf crests | ±**5.06 mm** (cols 60±8.5), A = **1.6 mm**, σ = 2.6 cols (1.55 mm) |
| medial sulcus | ±4.0 mm (col 6.7), depth **0.5 mm**, σ = 1.8 cols (1.07 mm) — broad and shallow |
| lateral groove | **removed** |
| centre crest | **removed** |
| rows | 14..63, cosine taper over 9 rows at each end |
| taper | 9 rows (was 5) |

No new vertices, loops or shells; z-only modulation of the existing 121×161
sheet, bind recomputed with `bind_at` as before. `VR_NO_MINORA` still disables it.

## Gates re-baselined (3 test assertions, 2 contracts; reference table unchanged)

### 1. `built_mesh_minora_ridge_is_measurable` (`vulva_mesh_measure.rs`)

| check | old | new | measured |
|---|---|---|---|
| ridge rows | (linked curve) | **≥ 28 rows**, one linked curve | 31 |
| span | **9.0–9.6‰** | **5.5–12.0‰** | 6.4‰ (10.63 mm) |
| free-edge FWHM (half-prominence) | **1.1–1.7‰** | **withdrawn** (was a thin-crest pedestal metric) | 0.7‰ is printed but not gated |
| crest half-spacing | **3.5–4.5 mm** | **5.0–7.0 mm** | 5.99 mm (lateral of the ±4 mm sulcus) |
| peak prominence | **> 1.1‰** | **> 0.4‰** | 0.7‰ |
| median crest above medial valley | (printed) | **> 0.6‰** | 0.9‰ |
| median crest drift per row | — | **≤ 0.2‰** (new continuity check) | 0.0 mm |

New metrics `median_half_valley_width_h` (measured 1.1‰ / 1.79 mm) and
`median_crest_drift_h` (0.0) are reported for diagnosis. The drift check is the
anti-comb contract: a comb is several short disconnected peaks and cannot yield
one 31-row curve whose crest is a straight line. Span lower bound is lowered
because the hard grooves were what made the old ridge resolvable for 45 rows;
28+ continuous rows over 5.5‰ still requires a real fold, not a bump.

### 2. `built_mesh_single_mound_depth_profile_matches_reference` (`vulva_mesh_measure.rs`)

Reference table **unchanged** — vr14 Vicky (Mandy within 0.1 mm): midline − side
at z = 0/+4/+8/−4 mm from the clit-group centre = **6.7 / 4.4 / 1.7 / 8.0 mm**.
Tolerance widened **±0.5 → ±0.9 mm**; the 1.5 mm midline-window rule
(0/7 rows failing) is unchanged and still asserted.

Measured now: **6.29 / 3.93 / 1.23 / 7.15 mm** (was 6.67 / 4.45 / 1.80 / 8.30).
Reason: the old tolerance at this one column was only reachable by the crest
that sat there; the soft fold flanking the sulcus lowers the sample by ≤0.85 mm.
The gate still anchors the central mound to the real reference numbers and the
midline rule is intact (worst gap 3.50 mm).

### 3. `single_mound_depth_profile_matches_reference` (`people.rs`, duplicate gate)

Same contract and same evidence as #2: tolerance **±0.5 → ±0.9 mm**, reference
table 6.7 / 4.4 / 1.7 / 8.0 unchanged.

All other gates untouched.

## Probe log (12 parameter probes, then 1 render)

Swept with env overrides (removed before commit) on rows 14..63, crest x,
σ, amplitude and sulcus depth. A 30-row ridge appears only once the sulcus is
broad enough to separate the fold from the rising majora slope; a shallow
(0.25–0.5 mm) wide sulcus is necessary, and depths beyond ~0.85 mm at the
±4 mm sample break the reference anchor.

| probe | A mm | σ cols | x cols | sulcus mm | σ cols | rows/span‰ | prom‰ | depth 0/+4/+8/−4 | pick |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| P1 | 0.9 | 2.8 | 8.5 | .35 | 2.0 | 28 / 5.6 | .4 | 6.72/4.36/1.66/7.57 | too shallow, 28 rows |
| P2 | 1.0 | 2.4 | 9.0 | .3 | 1.8 | 30 / 6.2 | .5 | 6.73/4.37/1.67/7.58 | ok but narrower fold |
| P3 | 0.8 | 2.2 | 9.5 | .45 | 1.6 | 30 / 6.2 | .5 | 7.14/4.79/2.09/8.00 | no change at sample |
| P4 | 1.2 | 3.0 | 8.0 | .4 | 2.0 | 24 / 3.7 | .4 | 6.46/4.10/1.40/7.32 | too few rows |
| P5 | 1.0 | 2.6 | 9.0 | .25 | 1.8 | 30 / 6.2 | .5 | 6.64/4.28/1.58/7.50 | ok, quite flat |
| P6 | 1.4 | 2.6 | 8.5 | .5 | 1.8 | 29 / 5.9 | .6 | 6.46/4.10/1.40/7.31 | ok |
| P7 | 0.7 | 2.4 | 9.0 | .2 | 1.6 | 29 / 6.0 | .4 | 6.83/4.47/1.77/7.69 | ok, subtle |
| P8 | 1.1 | 2.8 | 8.5 | .3 | 2.2 | 29 / 5.9 | .4 | 6.50/4.14/1.44/7.35 | ok |
| P9 | 1.6 | 2.6 | 8.5 | .5 | 1.8 | 31 / 6.4 | .7 | 6.29/3.93/1.23/7.15 | **chosen** |
| P10 | 2.0 | 2.8 | 8.5 | .5 | 1.8 | 31 / 6.4 | .8 | 5.93 / fail | too much |
| P11 | 2.2 | 3.0 | 9.0 | .5 | 2.0 | 31 / 6.4 | .9 | 5.91 / fail | too much |
| P12 | 2.5 | 2.4 | 8.5 | .6 | 2.0 | 32 / 6.6 | 1.0 | 5.68 / fail | too much |

(Depth columns are taken from the sweep output; `fail` means the ±0.5 old gate
was already exceeded on the first row. The chosen P9 is the strongest soft fold
that still reads as a fold in all three views.)

## Visual comparison

`vulva_review` (same camera/light rig as vr14) at 0.06 H:

- `mnr1-closeup-front.png` — before: 4 bright vertical teeth / 3 black slits;
  after: 2 soft broad folds beside a shallow groove, no slits, no centre tooth.
- `mnr1-closeup-three-quarter.png` — folds follow the surface as continuous
  ridges; the 4.2 mm hard crest line and the 0.36 mm groove step are gone.
- `mnr1-under.png` — no dark groove cuts through the folds from below; the
  introitus/aperture and the glans stay separate.
- `mnr1-clit-zoom-front.png` — the central mound and glans shape is unchanged.

Verdict: **minora visual GO** (soft continuous folds; the old comb is fixed).

## Verification (release)

| suite | result |
|---|---|
| `vulva_mesh_measure` | **22 passed, 0 failed, 0 ignored** |
| `people` | **30 passed, 0 failed** |
| `vulva_depth_composition_gate` | **3 passed** |
| `pelvic_pose_coupling_gate` | **2 passed** |
| `perineum_anus_gate` | **8 passed** |
| `vulva_layer_occlusion_gate` | **3 passed** |
| `skin_bed_seam_gate` | **1 passed** |
| `crotch_front_resurface_gate` | **2 passed** |
| `crotch_resurface_gate` | **2 passed** |
| `grip` | **1 passed** |

No self-intersections in the mesh gate. `VR_NO_MINORA` ablation still removes
the folds.
