# Vulva bed patch pass 2 — C1 analytic layer surface, gates green

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-bed-patch`
on `98e968e4` (pass 1). Follows the lead's next-single-change directive:
sample a C1 smooth analytic field for the vulva layer instead of the bilinear
`SkinBed::height_at`; fix the two people failures, the pose rim-flush host
basis, re-run all gates + renders, add a bed-seam gate.

## What changed (vs 98e968e4)

1. **C1 analytic layer surface.** `SkinBed::tps` is a thin-plate spline
   (`r² log r` + affine, f64 Gaussian elimination) through the block's
   natural (pre-recess) heights; `SkinBed::surface_z(x,y)` =
   `tps(x,y) − dish_depth(x,y)` (C∞, same formula the dense vertices are set
   from). `pelvic::female` now uses `surface_z`, not `height_at` (bilinear):
   the layer's z is no longer a piecewise-linear resample of the dense
   triangles → the faceted shading is gone. The 48-step diffusion and the
   post-diffusion `midline_restore` are **removed** (the TPS natural surface
   + dish alone lands the depth profile within tolerance).
2. **z retune** (`vulva_z_shift` DZ): `[-4.73, 1.98, -1.79]` mm →
   glans dz −0.01, introitus +0.02, fourchette −0.11 mm.
   Depth profile: **6.65 / 4.41 / 1.77 / 8.28 mm** (targets 6.7/4.4/1.7/8.0
   ±0.35). Row max at z=+8 mm is column 60 again (was 61).
3. **Aperture rim tightened** (`pelvic::female`): rim vertices are spread
   by **equal arc length** around the eccentric oval (rx:ry 8.5:1) instead of
   equal angle, plus a tiny alternating 3 % radial scallop (≤0.16 mm). With
   the smooth bed the old z-wiggle no longer adds area to three consecutive
   oval vertices (curvature radius ≈10 mm, spacing 0.56 mm → <1e-8 m²);
   the woman 3 1.50 m clean-geometry gate is green again. Throat rings use
   the same thetas.
4. **Wrap path**: `reflow` recomputes the dense sheet from its binds; the
   analytic formula belonged to the unwrapped natural samples, so after a
   wrap `surface_z` falls back to the bilinear bed sample (`formula=false`).
   Wrap results (pose gate) are green; the C1 smoothness is lost only after
   a body wrap for now.
5. **Pose gate**: the rim-flush measure now compares the outer rim to the
   **dense bed** (rest-xy locate → bary of posed `skin_bed.place(skin)`),
   falling back to the coarse host bary point where no bed exists (the layer
   top rim above the patch's top boundary). Rest + wrap + all poses green.
6. **vulva_mesh_measure suite**: `built_from` no longer treats the dense
   bed block as part of the 121x161 layer (skip `skin_bed.vertex_count()`
   appended verts / their triangles); the rim-flush audit gate compares
   against `skin_bed.height_at` where the bed exists. The 121x161 topology
   itself is unchanged.
7. **New gate `tests/skin_bed_seam_gate.rs`**: every boundary vertex of the
   bed is a zero-offset point on a host boundary edge (bary on edge, local
   0), the original boundary edge is fully subdivided k/8, the kept body
   triangle exists across every boundary edge, posed (Walk 0.3 s) boundary
   vertices stay exactly on the posed straight body edge, and every hidden
   body triangle is under the bed outline.

## Gates (all green)

| suite | result |
|---|---|
| `people` | **29 passed, 0 failed** |
| `pelvic_pose_coupling_gate` | **2 passed** |
| `vulva_mesh_measure` | **12 passed, 0 failed, 9 ignored** (22 total) |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `skin_bed_seam_gate` (new) | 1 passed |

Rim flush (audit gate): 560 outer-rim verts, median **0.192 mm**, max
**0.288 mm** (against the dense bed); pose gate rest `rim_p95 < 0.5 mm`.

## Renders (`vulva_review`, same cameras/light as `reg-vr14-*`)

- [bed2-closeup-front.png](figures/vulva/bed2-closeup-front.png)
- [bed2-closeup-three-quarter.png](figures/vulva/bed2-closeup-three-quarter.png)
- [bed2-under.png](figures/vulva/bed2-under.png)
- [bed2-clit-zoom-front.png](figures/vulva/bed2-clit-zoom-front.png)
- [bed2-open-front.png](figures/vulva/bed2-open-front.png)
- [bed2-closeup-lateral.png](figures/vulva/bed2-closeup-lateral.png)
- bed-only proof (`VR_NO_LAYER=1`):
  [bed2-nolayer-closeup-front.png](figures/vulva/bed2-nolayer-closeup-front.png),
  [bed2-nolayer-closeup-three-quarter.png](figures/vulva/bed2-nolayer-closeup-three-quarter.png)

**Visual read:** the faceted shading is gone — the anterior crotch is now a
smooth continuous surface. Comparing `bed2-nolayer-*` with the old
`reg-vr14-*` shows the rectangular bench / step wall is replaced by a smooth
dished sheet (same as pass 1 at bed level). **Still not anatomically
convincing:** the vulva reads as a low smooth mound with a dark slit and two
low ridge bands; no hood/minora undercut, no convincing interlabial folds.
The crotch silhouette is smooth but still plain. This is a base-quality
improvement, not an accepted final look.

## Known limitations

- The analytic S is C∞, but the dense **mesh** is its linear interpolant:
  max |height_at − surface_z| at dense-edge midpoints is ~0.45 mm on woman
  12 (max dense edge 4.2 mm). The layer therefore rides S while the bed
  triangles are its chords; sub-mm, no cracks, but not exact.
- After a body wrap (`add_rest_offsets`/`rebuild_pelvic`) `surface_z`
  reverts to the bilinear bed sample (C1 smoothness lost in the wrapped
  case only).
- The 3 % rim scallop and equal-arc thetas shifted the rim vertex positions
  slightly (extent tolerance still passes).
- Hood/minora undercut is still the open visual item.

## Reproduce

```
cargo test --release -p foreplay-people --test people
cargo test --release -p foreplay-people --test pelvic_pose_coupling_gate
cargo test --release -p foreplay-people --test vulva_mesh_measure
cargo test --release -p foreplay-people --test skin_bed_seam_gate
cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr-bed2
VR_NO_LAYER=1 cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr-bed2-nolayer
```
