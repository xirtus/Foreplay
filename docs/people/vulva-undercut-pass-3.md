# Vulva undercut pass 3 — bell-tapered, phase-arched same-sheet hood lip

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-undercut-3` from undercut-2 `621f513c`
(audit-18 absolute overhang gate active; green same-sheet y-wave hood).
**Only file changed:** `crates/foreplay-people/src/pelvic.rs` (hood block).

## Result — the shelf is now an arch (still a modest fold, not a full hood)

Pass 2's y-wave used one amplitude for every column inside `|i-60| <= 7`,
so its crest was a straight horizontal lid. Pass 3 makes the amplitude a
parabolic **bell of |x|** and the **phase** (crest row) a function of |x|²:

```
lat   = |i - 60| / 12
bell  = 1 - lat^2                         (zero at the lateral support edge)
fade  = 1 - smoothstep(7, 12, |i - 60|)
y(i,j)= y0 + (y1-y0)*s + 3.5mm * bell * sin(2*pi*(s + 0.15*lat^2))
q.y  += (y - y_midline) * fade
q.z  += (z_linear - z_midline) * fade
```

Rows `J0=34..J1=62` (unchanged, same 121x161 sheet, no new vertices, no new
loops, no shell). `s=(j-34)/28`, `z` linear in row (section remains a graph
over z, so a section cannot self-cross). The crest peaks at the midline and
sweeps down/back toward the sides; the amplitude tapers to 0 at |i-60|=12.

| metric | pass 2 (621f513c) | **pass 3 (this commit)** |
|---|---:|---:|
| front double-hit (0.12 mm pitch) | 36.95 mm² (2566 samples) | **19.28 mm² (1339 samples)** |
| projected back-facing (n_z<0) | 37.44 mm² (373 of 5602 tris) | **19.15 mm² (305 of 5602 tris; 3.02 %)** |
| projected window area | 670.20 mm² | 633.61 mm² |
| non-adjacent self-intersections | 275 | **271 (−4; no grid×grid)** |
| topology | 1 comp, loops [560,42], chi 0 | unchanged (1 comp, loops [560,42], chi 0, winding 0, nonmanifold 0) |
| unreferenced vertices | 26 | 26 |
| depth 0/+4/+8/−4 mm | 7.07 / 4.63 / 1.94 / 7.93 | **7.07 / 4.63 / 1.94 / 7.93 unchanged** |
| midline window | 0/7 fail, worst 6.821 | unchanged 0/7, worst 6.821 mm |
| rest symmetry | gate green | max |dz| 0.664 mm, mean 0.119 mm, 298/9660 over 0.5 mm (gate green) |
| throat flare | 1.079× | unchanged (gate green) |

Why 19.28 is the right size: the audit-18 reference (vr14 Vicky) is
**18.88 mm²**. Pass 2's 36.95 was ~2× the reference — that oversized lid is
what read as a shelf. Pass 3 lands at the measured reference area while the
lateral taper shapes it into an arch.

## Tests (this tree, post-commit content)

```
cargo test --release -p foreplay-people --test vulva_mesh_measure
  → 14 passed; 0 failed; 7 ignored  (overhang gate active, passes 19.28 >= 8, 19.15 >= 1)
cargo test --release -p foreplay-people --test people                         → 29 passed
cargo test --release -p foreplay-people --test pelvic_pose_coupling_gate      → 2 passed
cargo test --release -p foreplay-people --test skin_bed_seam_gate             → 1 passed
cargo test --release -p foreplay-people --test crotch_front_resurface_gate \
      --test crotch_resurface_gate                                       → 2 passed + 2 passed
cargo test --release ... pending_built_layer_has_no_self_intersections -- --ignored
  → reports 271 (was 275); the ignored gate still fails 271 != 0, as before.
```

## Probes (44 configurations; release, woman(12,1.66,60), world 0.12 mm gate)

A temporary env-parameterised harness (VH_BELL/AMP/PHASE/FADE/ARC/ASYM/YLIFT/
J0/J1, removed from the committed code) let every probe run without a rebuild.
Columns: double mm² / back mm² (back tris) / SI.

| # | probe | double | back (tris) | SI | verdict |
|---:|---|---:|---:|---:|---|
| 0 | pass 2 (amp 4, bell off) | 36.95 | 37.44 (373) | 275 | baseline (shelf) |
| 1 | bell1 amp4 | 24.61 | 24.73 (317) | 275 | pass, too small |
| 2 | bell1 amp5 | 39.30 | 39.52 (353) | 275 | pass |
| 3 | bell1 amp6 | 55.11 | 55.22 (393) | 275 | pass, oversized |
| 4 | bell0.5 amp4 | 29.61 | 29.76 (349) | 275 | pass |
| 5 | bell0.5 amp5 | 46.61 | 46.72 (393) | 275 | pass |
| 6 | bell0.5 amp6 | 64.61 | 64.85 (433) | 275 | pass, oversized |
| 7 | bell1 amp5 ph .05 | 39.27 | 39.48 (353) | 275 | pass |
| 8 | bell1 amp5 ph .10 | 40.88 | 40.90 (381) | **271** | pass |
| 9 | arc .3/.5/.6 (windowed s) | 39.3 | 39.5 (353) | 275 | no effect (sin crests symmetric) |
| 10 | bell1 amp6 ph.08 arc.3 | 55.15 | 55.30 (385) | 275 | pass |
| 11 | bell2 amp6 | 43.06 | 43.30 (329) | 275 | pass (sharper centre) |
| 12 | bell1 amp5 fade0 5 | 36.46 | 36.58 (321) | 275 | pass |
| 13 | bell1 amp5 f4 f10 | 30.02 | 30.26 (265) | 275 | pass |
| 14 | bell1 amp5 ph .15 | 42.98 | 42.74 (381) | **271** | pass |
| 15 | bell1 amp5 ph .25 | 46.77 | 46.49 (381) | **271** | pass |
| 16 | bell1 amp5 ph .1 f5 f10 | 32.75 | 32.70 (305) | **271** | pass |
| 17 | bell1 amp5 f4 f8 | 25.33 | 25.61 (225) | 275 | pass (narrow) |
| 18 | bell1 amp6 f4 f8 | 35.35 | 35.72 (249) | 275 | pass (narrow) |
| 19 | bell1 amp5 asym .3 | 39.47 | 39.70 (357) | 275 | pass (L/R amp ±30 %) |
| 20 | bell1 amp5 ylift +1 / −1 mm | 39.54 / 39.34 | 39.58 (361) | 275 | pass (no visual gain) |
| 21 | bell1 amp5 J0=38 J1=60 | 47.46 | 47.69 (317) | 275 | pass (shorter arc, stronger) |
| 22 | bell1 amp5 J0=36 J1=64 | 39.24 | 39.52 (353) | 275 | pass |
| 23 | bell1 amp5 ph .12 f5 f11 | 35.73 | 35.71 (333) | **271** | pass |
| 24 | bell0.5 amp5 ph .15 | 51.91 | 51.70 (429) | **271** | pass |
| 25 | bell1 amp5 ph .15 arc .5 | 39.24 | 39.43 (349) | 275 | pass (arc inert) |
| 26 | bell1 amp5 ph .15 f5 f10 | 34.17 | 34.04 (309) | **271** | pass |
| 27 | **bell1 amp3.5 ph .15** | **19.28** | **19.15 (305)** | **271** | **ACCEPTED** (≈ vr14 18.88) |
| 28 | bell1 amp4 ph .15 | 26.81 | 26.66 (333) | 271 | pass |
| 29 | bell1 amp4 ph .20 | 28.31 | 28.13 (333) | 271 | pass |
| 30 | bell1 amp4.5 ph .15 f5 f10 | 27.56 | 27.56 (277) | 271 | pass |
| 31 | bell1 amp5 ph .15 f6 f11 | 38.72 | 38.43 (337) | 271 | pass |
| 32 | bell1 amp5 ph .2 f5 f10 | 35.70 | 35.48 (301) | 271 | pass |
| 33 | bell0.7 amp4 ph .15 | 30.33 | 30.14 (357) | 271 | pass |
| 34 | bell1 amp4 ph .15 f5 f10 | 21.41 | 21.36 (257) | 271 | pass |
| 35 | bell1 amp4 ph .15 f6 f12 | 25.80 | 25.52 (309) | 271 | pass |
| 36 | bell1 amp5 ph .1 asym .2 | 41.04 | 40.95 (381) | 271 | pass (asymmetry adds little) |
| 37 | **lower over the glans** J0=20 J1=48 amp4 | 24.60 | 24.73 (317) | **385** | **reject: SI +110** |
| 38 | same amp3 | 10.99 | 11.12 (229) | **381** | reject: SI +106 |
| 39 | J0=22 J1=52 amp4 | 22.12 | 22.36 (317) | **447** | reject: SI +172 |
| 40 | J0=26 J1=54 amp4 | 24.28 | 24.73 (317) | **337** | reject: SI +62 |
| 41 | J0=28 J1=56 amp4 ph.1 | 25.03 | 25.36 (329) | **309** | reject: SI +34 |

All 14 accepted-band probes kept loops `[560,42]`, one component, chi 0.
The 5 lower-placement probes (37–41) were the only way to make the fold sit
**over the glans** (rows 34–62 are y 846.7–856.7 mm; the glans is y≈840.6 mm,
t=−0.0007 h); every lower placement broke the SI baseline. That is the open
visual gap: the arch is improved but the lip still hangs above the glans
rather than draping it.

## Visual verdict (honest)

Renders (same review set as pass 2, `vulva_review`):
- [uc3-compare-uc2-zoom.png](figures/vulva/uc3-compare-uc2-zoom.png) — left pass 2, right pass 3, clit-zoom-front crop (same crop/scale).
- [uc3-clit-zoom-front.png](figures/vulva/uc3-clit-zoom-front.png)
- [uc3-clit-zoom-three-quarter.png](figures/vulva/uc3-clit-zoom-three-quarter.png)
- [uc3-closeup-front.png](figures/vulva/uc3-closeup-front.png)
- [uc3-closeup-three-quarter.png](figures/vulva/uc3-closeup-three-quarter.png)
- [uc3-under.png](figures/vulva/uc3-under.png)

The front zoom shows the change clearly: pass 2 had a straight horizontal
top edge with square shoulders (the "lid"); pass 3 has an arched top edge
(parabolic bell) whose ends sweep down/back into the mound (phase term), and
the back-facing patch is half the size (305 vs 373 tris) at the reference
area. It reads as a soft arched fold rather than a shelf.

Not a finished hood: the free edge still sits above the glans (all lower-row
attempts add SI), no second underside loop / glans coverage, and the minora
tuck was not built (timebox). This is an incremental visual improvement over
pass 2, gate-green, and the first undercut since pass 2 not judged a flat
lid. Rejected probes are not committed (env harness removed before commit).

## Remaining

- Move the fold down onto the glans without new self-intersections
  (needs a row-warp that keeps the surrounding sheet intact, not the plain
  y-wave at rows 20–56, which adds 34–172 SI).
- Thin minora fold per side (same y-wave idea, shorter arc on |i-60|≈4–5 mm).
- Baseline 275 grid×throat-detail SI (now 271 after this change) and 26
  unreferenced vertices remain; 7 ignored pending gates remain.
