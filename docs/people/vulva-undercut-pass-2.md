# Vulva undercut pass 2 — same-sheet y-wave hood lip: **ACCEPTED as gate-green geometry, visual judgement still marginal**

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-undercut-2` from `f2d2ab81`.
**Base gate change:** adopted audit 18 (`0b042eb6`) in this branch as
`3c35bcab` — the overhang gate is now absolute world-space area.

## Result

A **same-sheet y-wave** over a monotonically rising z (rows 34–62, ±12
columns, amplitude 4.0 mm, fade |i-60| 7→12) gives a real undercut without a
new vertex, loop or shell.

| metric | baseline | accepted |
|---|---:|---:|
| front double-hit (0.12 mm pitch) | 0.03 mm² (2 samples) | **36.95 mm² (2566 samples)** |
| projected back-facing (n_z < 0) | 0.04 mm² (1 tri) | **37.44 mm² (373 of 5602 tris; 5.59 % of 670.20 mm² window)** |
| non-adjacent self-intersections | **275** | **275** (delta 0; grid×grid 0 → 0) |
| topology | 1 component, loops [560,42], chi 0 | unchanged (1 component, 2 loops, chi 0, winding 0, nonmanifold 0) |
| depth 0/+4/+8/−4 mm | 7.07 / 4.63 / 1.94 / 7.93 | unchanged |
| midline window | 0/7 fail | 0/7 fail (worst 6.821 mm) |
| throat flare | 1.079× | unchanged |

## Tests (this tree)

```
cargo test --release -p foreplay-people --test vulva_mesh_measure
  → 14 passed; 0 failed; 7 ignored     (was 13 active + 8 ignored; overhang gate UN-IGNORED)
cargo test --release -p foreplay-people --test people                → 29 passed
cargo test --release -p foreplay-people --test pelvic_pose_coupling_gate → 2 passed
cargo test --release -p foreplay-people --test skin_bed_seam_gate    → 1 passed
cargo test --release -p foreplay-people --test crotch_front_resurface_gate --test crotch_resurface_gate → 2 passed
```

The previously ignored `pending_clitoral_hood_has_an_overhang_and_covers_the_glans`
is now the active **`built_mesh_clitoral_hood_has_an_overhang`** (asserts
double-hit ≥ 8 mm² and back-facing ≥ 1 mm²).

### Baseline self-intersection count note

The round-5 handoff says 136; the measured `self_intersections` count on this
tree (`f2d2ab81` + audit-18 gate) is **275** = 269 grid×throat-detail + 6
detail×detail, 0 grid×grid. The accepted fold keeps that exactly at 275 and
adds no grid×grid crossing. (The 136 number could not be reproduced; treating
275 as the baseline is the conservative reading.)

## Construction (pelvic.rs::female, after the aperture cell decision)

Rows `J0=34 .. J1=62` of the 121×161 height-field sheet (above the glans,
inside the clit window) are re-swept: `s = (j-J0)/(J1-J0)`;

```
z(j) = z0 + (z1-z0)*s                    (linear → z is a graph over the row)
y(j) = y0 + (y1-y0)*s + 4.0mm*sin(2π s)  (wave → overhang/lip)
```

the displacement `(Δy,Δz)` is faded by `1 - smoothstep(7,12,|i-60|)` and
applied to the column's own baseline (so the ±4 mm groove depth survives
unchanged). Because `z` is linear in row index, every section (and every
intermediate faded column) is a graph `y(z)` and cannot self-cross; `z` is
not allowed to fold. The sheet, vertex count, boundary loops and throat are
untouched. Bind is re-expressed with `bind_at` for pose stability.

Why a *y*-wave rather than the pass-1 rolled *(y,z)* loop: the loop has to
pass the ascending limb on its way back to the top, which collapses into a
self-crossing at intermediate lateral amplitudes and with row/amplitude
changes (measured below). The y-wave crosses no limb: it only curls the
height field over z, which is exactly the definition of an overhang
(`∂y/∂z < 0` → `n_z < 0`) and creates the front-ray double hit.

## Probes (all measured; release, woman(12,1.66,60), world 0.12 mm gate)

| # | probe | double mm² | back mm² | SI total (grid⊂) | verdict |
|---:|---|---:|---:|---:|---|
| 1 | pass-1 fold re-applied as-is (h-scaled z absolute) | 39.27 | 121.68 | 499 (314) | reject: z sunk ~55 mm into body, depth +4 = 7.54 fail |
| 2 | pass-1 shape, z relative to row J0, y/z ×h | 105.26 | 121.68 | 680 (375) | reject: 1.66× oversized, SI |
| 3 | pass-1 shape, z relative, mm units (unit bug fix) | 34.33 | 34.97 | 533 (160) | reject: ascending↔return crossing |
| 4 | #3 at amp 0.5 | 3.08 | 3.44 | 400 (79) | reject: below 8, SI |
| 5 | underside-tucked section (return limb below baseline) | 32.60 | 34.97 | 551 (154) | reject: fade-column crossing at rows 27–31 |
| 6 | #5 at amp 0.6 | 8.50 | 8.76 | 523 (170) | reject: SI |
| 7 | y-wave 2.0 mm, rows 18–46, fade 7–10 | 3.17 | 3.19 | 347 (30) | reject: below 8, SI |
| 8 | y-wave 3.0 mm | 16.76 | 17.21 | 331 (18) | reject: SI |
| 9 | y-wave 4.0 mm, fade 7–10 | 32.46 | 34.69 | 317 (4) | reject: 4 grid SI at fade, +38 detail SI |
| 10 | #9 fade 7→12 | 35.18 | 37.44 | 315 (0) | grid SI 0, but +40 detail SI |
| 11 | #10 rows 32–60 | 36.95 | 37.44 | 295 (0) | closer (detail 295) |
| 12 | **#10 rows 34–62** | **36.95** | **37.44** | **275 (0)** | **ACCEPTED** |
| 13 | narrow fade 0–3 (wave 4) | 4.02 | 4.33 | 263 (0) | SI *below* baseline, but double-hit 4.02 < 8 |
| 14 | narrow fade 2–5 | 12.51 | 13.00 | 283 (22) | reject: SI |
| 15 | narrow fade 1–4 | 8.27 | 8.66 | 293 (32) | reject: SI |
| 16 | #10 rows 36–64 / 40–68 / 44–72 | 36.9–37.9 | 37.44 | 275 (0) | also pass; chose lowest 34–62 |
| 17 | #10 rows 34–58 (shorter arc) | 42.41 | 43.18 | 275 (0) | also pass; shorter arc stronger, kept 34–62 for softer slope |
| 18 | #10 fade 5→12 / 4→12 / 3→12 / 2→12 | 30.1 / 27.5 / 24.8 / 22.2 | 31.5 / 28.6 / 25.6 / 22.8 | 320 / 321 / 327 / 325 | reject: SI |
| 19 | #10 fade 8→12 | 37.45 | 40.33 | 317 | reject: SI |
| 20 | bell-taper/phase-shifted crest variant | — | — | — | not run: timebox; would answer the flat-crest look |

(18 distinct configurations were compiled/rerun; #17/#16 variants were extra
row/arc probes. All back-face/double-hit numbers are the world-space gate,
not the old cell-centre metric.)

## Visual verdict (honest)

Renders: [uc2-closeup-front.png](figures/vulva/uc2-closeup-front.png),
[uc2-clit-zoom-front.png](figures/vulva/uc2-clit-zoom-front.png),
[uc2-closeup-three-quarter.png](figures/vulva/uc2-closeup-three-quarter.png),
[uc2-clit-zoom-three-quarter.png](figures/vulva/uc2-clit-zoom-three-quarter.png),
[uc2-under.png](figures/vulva/uc2-under.png).

The fold is a real undercut now (373 back-facing tris, 36.95 mm² double hit)
and the throat collar is visibly covered by a lid at the clit zoom. But the
lateral amplitude is constant across |x| ≤ 4.16 mm, so the crest reads as a
**flat horizontal shelf/lid** rather than a soft arched hood; this is the
same boxy failure mode the pass-1 reviewer called out, just smaller and
gate-green. The fade is smooth and there are no added SI, so this is a
safe gate-green stepping stone, **not a visually accepted hood**.

The thin minora folds were **not built** in this pass (timebox exhausted on
the hood; the same y-wave mechanism is the obvious next candidate: shorter
row arc on the ±4–5 mm columns).

## Remaining

- Soften the hood look: center-weighted bell amplitude / phase-shifted crest
  (see #20) to arc the lip; keep the SI budget (only accept if 275 stays).
- Build thin minora folds with the same y-wave, shorter arc, smaller amplitude.
- Baseline 275 grid×throat-detail SIs (handoff said 136) and 26 unreferenced
  vertices remain; 7 ignored pending gates remain (minora ridge, closed slit,
  global row max, collar backfaces, anus, etc.).
- Two collar spikes still present (another agent's lane, untouched).
