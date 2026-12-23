# Vulva bed patch × reference-preset — boundary reconciliation (pass 1)

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `vulva-refpreset-bed-test`, merge `fa6a17c0` (preset branch
`36595c53`/`9e83cc1e` × bed `89728982`). Follow-up commit: the boundary
reconciliation below.

## Problem

Merging the C1 bed onto the reference-preset branch panicked in
`skin_bed.rs` (`debug_assert!(recess[a] < 1e-6 && recess[b] < 1e-6)`): the
block selection window (`|x| < 0.036 h`, `t ∈ (-0.016, 0.028)`) only lands
its boundary on un-recessed skin when a coarse vertex row happens to fall
between the recess support (`t ∈ (-0.0124, 0.01761)`, `|x| < 0.02803 h`) and
the window edge. Other bodies do not (e.g. woman(1, 1.68, 59): the lower
boundary row is at t ≈ −0.0119, still inside the recess taper →
recess 0.06–1.12 mm on boundary vertices).

## Fix: grow the block until its boundary is natural

`SkinBed::build` now computes the recess amount for every vertex and, after
the initial window selection, **loops**: if any boundary vertex still has
recess > 1e-6, include every triangle that touches that vertex (adds its
1-ring to the block) and recompute hidden/boundary. Repeat until the
boundary is entirely on natural skin.

- woman(1, 1.68, 59): hidden **56 → 80** triangles, boundary t range
  −0.0263..0.0236, no boundary recess.
- woman(12, 1.66, 60): already natural, unchanged (56 hidden).
- The dense boundary vertex offsets remain 0 (zero local offset, bary on
  the host edge) so the seam stays exact; new boundary rows are also on
  un-recessed skin.

Also fixed along the way (pre-existing on both parents, now green):
- `pelvic::tests::female_rim_is_flush_and_the_male_layer_is_closed` still
  measured the outer rim's local offset against the **coarse host body**.
  With the dense bed the rim rides the bed, so it now compares
  `rest z` with `skin_bed.height_at` where the bed exists (< 0.5 mm) and
  falls back to the local-offset check above the patch top.
- `Person::mesh` did not push `m.source` for the 121×161 layer block (the
  `PersonMesh::source` vector was shorter than positions; `grip` test
  indexed out of bounds). Added `m.source.push(anchor)` for layer vertices
  (and the bed already pushes its anchor).
- Not touched: `tests/likeness.rs::a_whole_person_is_read_off_a_model`
  fails on both parents too (preset text round-trip differs by a `face`
  line); pre-existing and unrelated to this merge.

## Gates (merged tree, release)

| suite | result |
|---|---|
| `people` | 29 passed |
| `pelvic_pose_coupling_gate` | 2 passed |
| `vulva_mesh_measure` | 12 passed / 9 ignored |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| `--lib` | 17 passed / 2 ignored |
| `grip` | 1 passed |
| `likeness` | 1 failed (pre-existing, both parents) |

## Renders (`vulva_review`, preset + C1 bed)

`docs/people/figures/vulva/rpbed1-{closeup-front,closeup-three-quarter,under,clit-zoom-front,open-front,closeup-lateral}.png`

Combined read: the rectangular bench is gone and the relief is smooth (C1
bed sampling + preset field). The relief itself still reads oddly from the
front — two bulbous upper lobes over a wrinkled column, the old two low
"blade" ridges flat; this is the preset's field shape (see its own
`rp1-vr14-*` for comparison) now sitting on the smooth bed. Not an accepted
final look.
