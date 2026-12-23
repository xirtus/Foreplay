# Vulva sculpt pass 20 — registered-frame field + gaussian recess: **REJECTED, code reverted**

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Base / final code:** `01b49799`
(branch `codex/genny-registered-sculpt`). The attempt below was built on top of
`01b49799` and then **reverted**; only this report and the rejected renders are
committed. No anatomy source changed in the committed tree.

## Result in one line

Both linked causes were attacked on the correctly registered coordinates:
the depth/anchor gates stayed green (exact numbers below), **but the renders
are still not credible and are worse at the aperture** — a coarse rectangular
bench survives and the new taller mound tears the snapped introitus rim.
Per the acceptance rule the attempt is rejected and reverted.

## What was tried

1. **Body recess** (`crotch::resurface_front`, A): replaced the plateau-in-x +
   two-row linear ramp with one separable gaussian dish
   `FRONT_DISH_PEAK_H 0.00704`, centre row `t=0.0030`, `sigma_t 0.0090`,
   `sigma_x 0.0200 h`, applied at the existing body vertices only.
2. **Vulva field** (`pelvic::female`, B): stopped evaluating the pass-18 field
   through the PCHIP shape map (`let t = vulva_shape_t(t_row)` → `let t = t_row`)
   and rewrote the whole anatomical field in the **registered frame**:
   - visible complex top ≈ `t +0.0068` (10.3 ‰ tall), bottom fourchette
     `t -0.0034`; glans row `t -0.0007`;
   - mid/side mound tables in mm vs `ymm` (mm above the glans row), knots at
     the gate rows; lateral `ridge` (sigma `0.0012 h`) + `±4 mm` groove
     `gx` (centre `0.0024`, sigma `0.0009`);
   - hood = the mound's low upper shoulder (no separate oval);
   - thin minora lips: crest `±5.2 mm`, sigma `0.0005 h`, 9.5 ‰ long
     (fourchette → `ymm 11.2`), ~1.2 ‰ wide, amplitude 1.58 mm;
   - labia majora / mons / commissure / sulcus re-placed in the registered
     frame (centre +0.0005, +0.017, +0.0052, ±0.0070); meatus narrowed;
     vestibule/introitus dimple narrowed to the cut.
3. **`vulva_z_shift`** re-tuned to the new midline: `[-7.27, -6.28, -3.48]` mm
   (was `[-4.10, +1.84, -1.55]`). Row-only → depth profile unaffected.

## Measured on the attempt (all gates green)

| gate | result |
|---|---|
| `single_mound_depth_profile_matches_reference` | 6.44 / 4.50 / 1.79 / 8.02 mm at z 0/+4/+8/−4 (targets 6.7/4.4/1.7/8.0, ±0.35); midline is row max (imax 60) at all four rows |
| `registered_vulva_landmarks_hit_the_corrected_reference_anchors` | glans dz −0.33, introitus dz −0.22, fourchette dz +0.23 mm; dy +0.03 / −0.11 / −0.12 |
| `people` | 29 passed, 0 failed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `pelvic_pose_coupling_gate` | 2 passed |

The gate tolerances are met, but the geometry is not acceptable: the
calibration needed a much taller centre (midline table up to 8.6 mm, meatus pit
deepening), which amplifies the pre-existing coarse-mesh problem.

## Why it was rejected (actual renders)

Rejected renders (our own mesh, same `vulva_review` cameras/light as `vr14-*`):

- [rejected-r20-closeup-front.png](figures/vulva/rejected-r20-closeup-front.png)
- [rejected-r20-closeup-three-quarter.png](figures/vulva/rejected-r20-closeup-three-quarter.png)
- [rejected-r20-under.png](figures/vulva/rejected-r20-under.png)
- [rejected-r20-open-front.png](figures/vulva/rejected-r20-open-front.png)
- [rejected-r20-clit-zoom-front.png](figures/vulva/rejected-r20-clit-zoom-front.png)

1. **The rectangular bench is still there.** A gaussian dish cannot hide it:
   the MHR anterior body has no vertex rows between `t −0.0035` and
   `t +0.0085` and only columns at ~0/15/26/36/44/53 mm. A smooth function
   sampled on that lattice still produces big planar quads with a straight
   polygonal boundary (light dome + dark slab in the render). Only a **local
   body subdivision** (new vertex rows/columns, and the Basis/weight changes
   that implies) can make the transition continuous, or the recess must be
   removed and the depth solved in the layer.
2. **Aperture rim tears.** The introitus boundary snap stores a linear z fit
   and the rim collar is anchored to the old smooth field. With the taller
   registered mound the cut boundary z no longer matches its neighbours →
   visible sharp skin-coloured shards / a slit gap at the introitus
   (both neutral and open). The scalar field is not compatible with the
   current boundary-snap code without reworking the collar.
3. **Hood/minora still not reading as soft folds**: the mound is a lumpy
   vertical stack (glans/hood) with the labia lips adding a noisy band; no
   undercut, no free edge, no real cavity (inherent to a single height field).
4. The deep narrow meatus pit needed just to keep the row comparison green is
   itself an artifact (1.2 mm deep, 0.5 mm tall).

## Approaches considered (research rule: ≥12)

1. Registered-frame scalar retime with the old pass-18 tables (rejected:
   feature rows land at wrong landmarks).
2. **New mm tables in the registered frame** — implemented, gates green,
   visual rejected.
3–5. Re-time only the mound / only the minora / only the hood (same
   compression problem, each leaves the others squashed).
6. **Smooth gaussian recess** — implemented; cannot defeat coarse lattice.
7. Local body subdivision (extra rows/columns + weights/Basis) — the real fix
   for the bench, out of the timebox.
8. Remove the recess and absorb the depth in a row-only layer lift (breaks
   the anchor absolute-z budget / silhouette).
9. Shallow recess turned into a soft mound (silhouette risk, anchors).
10. Anisotropic gaussian 'fold' sum field (equivalent to 2, no undercut).
11. Explicit thin hood + minora shells (undercut) on the mound — separate
    task; prior attempts caused seams.
12. Multi-view silhouette/SDF-driven sculpt (out of timebox).
13. Local RBF/Poisson solve from contour constraints (out of timebox).
14. Multi-scale envelope+fold+crease displacement (needs the subdivision too).

## What to do next

- Do the **local anterior body subdivision** first (a true quad patch with
  ~1–2 mm rows/cols, owned weights, Basis/bind adjustments) — then the
  gaussian/analytic recess can be smooth, and the layer's rim seam stays
  flush. Do not retune the scalar field again before that exists.
- Re-do the mound field in the registered frame (this report's tables are a
  starting point) **together with** a new rim handling: boundary z should be
  taken from the local field (not a global linear fit) before snapping.
- Under/minima free edges require a real shell (undercut) — a height field
  cannot deliver the reference's back-facing lip read.
- The accepted baseline (01b49799) still passes its gates; the p18 numbers
  6.7/4.4/1.7/8.0 are unchanged in the committed tree.

## Reproduce

```
# baseline (current committed code)
cargo test --release -p foreplay-people --test people
cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr20

# rejected attempt: re-apply the patch described above (not in git); gates
# printed 6.44 / 4.50 / 1.79 / 8.02; renders are the rejected-r20-*.png files.
```
