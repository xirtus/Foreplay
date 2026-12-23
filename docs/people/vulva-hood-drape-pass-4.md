# Vulva hood drape pass 4 — the lip reaches the glans only by breaking gates; rejected

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-hood-drape` from composed candidate `625e2c7c`
(collar + SI 0 + tapered hood + perineum + minora, 16 active gates green).
**Code changed:** none. This commit is docs + renders only; the temporary
env-parameterised probe harness in `pelvic.rs` / `vulva_mesh_measure.rs` was
removed and the tree is `625e2c7c` geometry again.

## Verdict — rejected, no geometry committed

`625e2c7c`'s hood is still the pass-3 bell wave over rows **34..62** with
`AMP = 3.5 mm`; its free lip bottoms at **y = 850.34 mm** (row 53), while the
glans anchor (t = −0.0007 h) is **row 17, y = 840.65 mm** and the glans bump
spans rows 15–22 (y 839.94..842.43). So the lip sits ~9.7 mm above the
anchor and ~7.9 mm above the top of the glans bump: still a shelf above the
glans, not a drape over it.

I tried to convert it into a drape, 60+ probe configurations. What I found:

* **Lower-row placement still fails after topology-2 + minora.** Re-running
  pass 3's lower-row wave (`J0` 20–28) adds **64–112** non-adjacent
  self-intersections (grid×grid and grid×detail) — the topology fix (which
  removed the 18 detail×detail seam-tip pairs) did not change this.
* **Deepening the same wave** does bring the lip down toward the glans, but
  from AMP 8 on the **minora centreline lift at row 54** (needed by the
  active depth gate) breaks z-monotonicity at the lip → SI. Removing just
  that lift gives SI 0 at AMP 13 — but then the depth gate reads −0.01 mm
  (target 1.7 ± 0.5) at its row-54 sample.
* **AMP 5–7** are SI-free but drop the **minora ridge span** below the active
  9.0–9.6 ‰ gate (8.986 / 8.852 / 8.718 ‰). The largest all-green amplitude
  is **AMP 4**: double-hit 26.76 mm², lip 849.89 mm — visually the baseline.
* **AMP 12–13** also break the active **midline-window** gate (2/9 and 4/11
  rows below 1.5 mm) once the fold rows enter the z ∈ [−4, +4] window.
* Visually the only configuration whose lip actually reaches the glans
  (AMP 13, row-54 lift skipped) reads as a **fluted hanging curtain** over a
  fully buried glans, with ragged slit openings at the hem — not an arched
  preputial hood. Rejected on the visual as well as the gates.

## Anchors measured on `625e2c7c` (midline, woman 12, 1.66 m, 60 kg)

| row | y mm | z mm | note |
|---:|---:|---:|---|
| 16 | 840.29 | 70.78 | glans bump |
| 17 | 840.65 | 70.47 | **glans anchor** t = −0.0007 |
| 20 | 841.72 | 74.00 | glans bump |
| 22 | 842.43 | 76.71 | top of glans bump |
| 23 | 842.79 | 79.81 | plateau starts (after glans) |
| 33 | 846.36 | 80.73 | last row before the wave |
| 34 | 846.72 | 79.40 | wave J0 |
| 53 | 850.34 | 81.91 | **baseline lip (local y min)** |
| 55 | 850.71 | 82.17 | wave trough |
| 62 | 856.71 | 83.02 | wave J1 |

The depth gate samples **rows 23, 33, 44, 54** (it picks the row by the
untouched column-0 y, not the warped midline y). The minora pass lifts the
centreline on exactly those rows (`m`, weights 1.0/0.8/0.7/0.7, peak
A_MM = 2.0 mm → +1.4 mm at row 54) so their mid-side depth survives.

## Probe tables (harness removed; release; same 0.12 mm overhang metric)

Columns: front double-hit mm² / projected back-facing mm² / non-adjacent SI.
All accepted-band probes kept loops **[42, 560]**, 1 component, χ 0.

### A. Lower-row placement re-probe after topology-2 (baseline amplitude 4)

| J0..J1 | AMP | double | back | SI | verdict |
|---|---:|---:|---:|---:|---|
| 20..48 | 4 | 25.91 | 26.66 | **98** (grid×grid 36, grid×detail 62) | reject |
| 20..48 | 3 | 11.46 | 12.06 | **72** | reject |
| 22..52 | 4 | 23.79 | 24.31 | **112** | reject |
| 26..54 | 4 | 25.68 | 26.66 | **112** | reject |
| 28..56 (ph .1) | 4 | 24.74 | 25.38 | **64** | reject |

### B. Deepen the existing wave (J0=34, J1=62)

| AMP mm | double | back | SI | other gate |
|---:|---:|---:|---:|---|
| 3.5 | 19.22 | 19.15 | 0 | baseline (green) |
| 4 | 26.76 | 26.66 | 0 | **all gates pass** (lip 849.89) |
| 5 | 42.93 | 42.74 | 0 | minora span 8.986 ‰ FAIL |
| 6 | 59.79 | 59.61 | 0 | minora span 8.852 ‰ FAIL |
| 7 | 76.90 | 77.16 | 0 | minora span 8.718 ‰ FAIL |
| 8 | 94.18 | 95.02 | 9 | SI (row 54 lift) |
| 9 | 111.21 | 113.01 | 16 | SI |
| 11 | 141.25 | 149.34 | 27 | SI |
| 13 | 164.82 | 180.76 | 25 | SI; lip 841.18 (row 54) |

Lip y vs amplitude: 4 → 849.89, 5 → 848.0, 7 → 846.0, 9 → 845.0,
11 → 843.13, 13 → 841.18 (glans anchor 840.65).

### C. SI attribution — minora row-54 centreline lift

* AMP 9 (16 pairs, all grid×grid, rows 53–56 × cols 58–62). Skipping the
  row-54 centreline lift → **SI 0** (111.23 / 113.01). Skipping row 44 or
  rows 23+33 instead → still 16. So row 54 is the sole offender at AMP 9.
* AMP 13, skip row 54 only → **SI 0**, double 164.84, back 180.76, lip
  841.18 — but depth `zmm+8` = **−0.01 mm** (row 54; needs 1.7 ± 0.5).
  With the lift: depth 6.67 / 4.03 / 1.34 / 7.93 (all pass) but SI 25.
* Cause: with the wave, z(row 54) = 81.99 mm; the lift takes it to 83.39 while
  row 55 is 82.12 → z is no longer monotone at the hairpin, the lip folds
  forward and neighbouring quads cross.

### D. Other compensation / shaping attempts (all rejected)

| attempt | result |
|---|---|
| SIDE: row 54, lower the ±7-col leaf instead of centre lift (AMP 13) | depth 1.34 pass, **SI 38** |
| SIDE2: taper minora leaf over rows around 54 + drop centre lift (AMP 13) | depth 1.99 pass, **SI 31**; σ1 → 39 |
| ZFLAT: clamp z after row 54 to the lifted lip level (AMP 13) | **SI 50**; midline window 4/11 |
| phase at AMP 9: 0 / .05 / .08 / .25 | SI 18 / 18 / 18 / 49 (phase not the cause) |
| bell² at AMP 9 | 87.31 / 88.32, SI 15 |
| window shift AMP 9: J0..J1 36..62 / 34..58 / 32..58 / 36..64 / 34..66 / 30..58 | SI 26 / 58 / 56 / 33 / 30 / 77 |
| ylift (translate the whole fold down): −2 / −4 / −6 mm; AMP5 −3 | SI 22 / 51 / 52 / 22 |
| minora span at AMP 7: 14..64 / 15..64 / 16..64 / 15..63 | span 9.9 / 9.65 / 9.4 / 8.50 ‰ (16..64 span passes but **SI 26**) |
| minora TAP 4–6 at AMP 5 | span unchanged 8.986; TAP 7 → 8.77 |
| minora A_MM 1.85–2.5 at AMP 7 | span unchanged 8.718; prominence 2.5–2.9 ‰ |

### E. Midline-window gate cliff (AMP, default window)

| AMP | rows below 1.5 mm | worst gap |
|---:|---|---:|
| 9 / 10 / 11 | 0/7 | 5.498 mm |
| 12 | **2/9** | −0.198 mm (row 54 1.34, row 55 −0.20) |
| 13 | **4/11** | −0.459 mm |

Below the gate, the fold rows 54–56 enter the z ∈ [−4, +4] window and the
midline stops being 1.5 mm forward of the ±4 mm column.

## Visual verdict (honest)

Renders of the deepest SI-free configuration (AMP 13, row-54 lift skipped;
depth gate fails) — the only one whose lip reaches the glans:

- [hd4-amp13-clit-zoom-front.png](figures/vulva/hd4-amp13-clit-zoom-front.png)
- [hd4-amp13-clit-zoom-three-quarter.png](figures/vulva/hd4-amp13-clit-zoom-three-quarter.png)
- [hd4-amp13-clit-zoom-under.png](figures/vulva/hd4-amp13-clit-zoom-under.png)
- [hd4-amp13-closeup-front.png](figures/vulva/hd4-amp13-closeup-front.png)
- [hd4-amp13-under.png](figures/vulva/hd4-amp13-under.png)

It does drape over the glans and has a huge undercut (back-facing
180.76 mm²; double-hit 164.84 mm²), but the front zoom shows a long fluted
curtain with three parallel ridges and a pointed hem hanging from the fold,
the three-quarter view shows a tall wall standing proud of the mound with the
glans fully buried, and the under view shows ragged slit openings at the hem.
That is not an arched preputial hood with a tapered free edge. **Rejected.**

The largest all-green amplitude (AMP 4: double 26.76 mm², back 26.66 mm²,
SI 0) was rendered too and is visually the baseline with a marginally deeper
fold:

- [hd4-amp4-clit-zoom-front.png](figures/vulva/hd4-amp4-clit-zoom-front.png)
- [hd4-amp4-closeup-front.png](figures/vulva/hd4-amp4-closeup-front.png)

Compare against the accepted-current baseline
[mn1-vr14-closeup-front.png](figures/vulva/mn1-vr14-closeup-front.png) and
the reference
[vr14-closeup-front.png](figures/vulva/vr14-closeup-front.png).

## Gate state after this pass

`625e2c7c` geometry, unchanged: `vulva_mesh_measure` **16 active pass /
5 pending ignored** (`people` 30, pose 2, seam 1, crotch 4 from the candidate).
No threshold relaxed, no gate edited, no code committed.

## What this implies for the next pass

Pushing the same-sheet y-wave further is boxed in by two coupled active gates
(depth row 54 ↔ minora centreline lift → SI; midline window ↔ lip below
~842.4 mm). A real hood drape probably needs a **separate hood-shell /
free-edge loop** (the vr14 audit's P2 recommendation: root on the mound,
~1 mm clearance over the glans, rolled free edge with visible back face)
rather than a deeper fold of the existing sheet.
