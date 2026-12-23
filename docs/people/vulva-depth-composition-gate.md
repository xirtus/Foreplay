# Vulva depth-composition gate — direct pixel proof of the composed mesh

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-composition-gate` @
`5c21c9ce` (composed candidate: 22/22 mesh gates, occlusion 3, perineum 8,
people 30). **No production code changed** — this pass adds a test, its
doc and class-map figures only. No push.

## Why

`vulva-visibility-pass-1.md` measured the pre-occlusion composed mesh on a
700² closeup-window census: **44.0 %** of layer-won pixels had another
surface within 1 mm, falling to **14.6 %** after the whole-triangle mask.
Pass 2 then added exact boundary clipping and its ray gates report 0
duplicates in the 14 mm eroded core and 0 in the boundary band. The final
independent review (`vulva-final-visual-review.md` @ `21af623a`) still quotes
“44 % of layer pixels have a competing bed/base surface within 1 mm” — but it
cites `vulva-visual-audit-pass-2.md` §3–4, i.e. the **pre-visibility-pass**
audit. Nothing measured the final composed image directly, so the 44 % read
could be stale or could be real. This pass closes that gap with a depth-
composition gate that rasterises the actual `Person::mesh` output.

## The gate

`crates/foreplay-people/tests/vulva_depth_composition_gate.rs` (3 active
tests). It re-uses the exact `vulva_review` orthographic projection
(`cam(0°, 2°)`, screen x = dot(d,right)·scale + W/2, y = H/2 − dot(d,up)·scale,
depth = dot(d,fwd), smaller wins) and the review's `clip_on` triangle window.

- **Camera 1 — clit window (primary):** `vr14-clit-zoom-front`:
  target `[0, y_pubis − 0.0108·h, 0.09]`, span `0.032·h` (= 0.0532 m for the
  seed-12 1.66 m fixture), 400×400 pixels (0.133 mm/px).
- **Camera 2 — close-up front (audit-comparable):** target
  `[0, 0.5·(y_min+y_max) − 0.011, 0.09]` from the sheet rest grid,
  span `0.06·h`, 400×400. This is the window in which the 44 % claim was
  originally measured.
- **Mesh:** `Person::mesh(&p.rest_skin())`, seed-12 female, rest pose. Every
  triangle is kept by the review's centroid clip window and classified as
  **layer** (the final `pelvic.vertex_count()` vertices — `Person::mesh`
  appends clip remainders before them) or **lower** (base skin + dense
  anterior bed + perineum bed + clipped remainders). Triangle counts after
  the window filter: clit 40,096 layer / 37,977 lower.
- **Depth:** two orthographic z-buffers (nearest per class), no backface
  culling, same barycentric inside test as `vulva_review::Canvas::draw`.
  `DEPTH_EPS = 1 mm` along the view ray (orthographic → linear distance; the
  audit's z-fight window).

Per-pixel classes (the `layer_any` denominator = pixels where the layer has
any surface at all, i.e. its projected footprint):

| class | definition | figure colour |
|---|---|---|
| layer won | layer surface nearest | blue (teal) |
| z-fight under layer | layer nearest, lower within 1 mm behind | magenta |
| **competing (1 mm)** | **lower nearest, layer within 1 mm behind** | **red** |
| **competing (far)** | **lower nearest, layer exists at any depth behind** | **orange** |
| lower only | base/bed skin outside the footprint | beige |
| no surface | background | black |

**Criteria (asserted):**

1. `competing_any` — pixels whose nearest surface is lower while a layer
   surface exists behind at any depth — is **0** (the directive's 100 %
   removal; the gate also checks the explicit `< 1 %` budget
   `MAX_COMPETING_FRAC`).
2. `competing_1mm` and `zfight_1mm` are **0** (no lower surface within 1 mm of
   the layer's visible surface — the old 44 % metric's condition).
3. Coverage is real, not a ray sample: layer footprint 45,200 px (clit) /
   64,141 px (closeup) of 160,000, and every one of those pixels shows the
   layer (`layer_won == layer_any`). No coverage is missing.
4. The gate is not vacuous: the same camera on the welded pre-occlusion mesh
   (base + beds + layer, no mask/clips) must show a large competing fraction,
   and the pass-1 whole-mask mesh must still show residual boundary-band
   competition. Those baselines are measured in the test and printed.

## Results — seed-12 female, 400×400, `Person::mesh` rest pose

### Clit window (`vr14-clit-zoom-front`, span 0.0532 m)

| metric | pre-occlusion (no mask) | pass-1 whole mask | **composed after pass-2 clips** |
|---|---:|---:|---:|
| layer footprint px | 45,200 | 45,200 | **45,200** |
| layer-won px | 39,812 | 43,535 | **45,200 (100 %)** |
| **competing base-skin px (any depth)** | 5,388 (**11.92 %**) | 1,665 (3.68 %) | **0 (0.0000 %)** |
| competing within 1 mm | 2,995 (6.63 %) | 943 (2.09 %) | **0 (0.0000 %)** |
| z-fight within 1 mm | 10,530 (23.30 %) | 3,232 (7.15 %) | **0 (0.0000 %)** |
| layer-won with lower within 1 mm | 7,535 (16.67 %) | — | **0 (0.0000 %)** |
| covered px (all classes) | 160,000 | 160,000 | **160,000** |

`covered` is the whole 400×400 window; lower-only pixels (114,800) are base
skin outside the layer footprint (beige in the figure), not competition.
After clipping, 43,146 / 45,200 layer pixels still have *some* lower surface
far behind (> 1 mm) — the back half of the closed body mesh visible through
the front raster — but **zero** within 1 mm, so it is not a competing
visible surface.

### Close-up front (span 0.06 h) — the 44 % claim re-measured

| metric | pre-occlusion | pass-1 whole mask | composed after pass-2 clips |
|---|---:|---:|---:|
| layer footprint px | 64,141 | 64,141 | **64,141** |
| old 44 % metric: layer-won with lower within 1 mm | **46.10 %** (29,571 / 64,141) | 5.79 % (3,715 / 64,141) | **0.00 % (0 / 64,141)** |
| competing base-skin px (any depth) | 1,559 (2.43 %) | 485 (0.76 %) | **0 (0.0000 %)** |
| z-fight within 1 mm | — | — | **0** |

The old 44.0 % reading is reproduced at **46.10 %** on the pre-occlusion
baseline at this 400² resolution, and the pass-1 mask leaves 5.79 % here
(the 700² audit reported 14.6 % — resolution/sampling differs; the point is
both are pre-clip numbers). The composed mesh after boundary clipping is
**0**. The final review's 44 % quote is therefore stale: it describes the
mesh before the visibility passes, not `5c21c9ce`.

## Figures

`docs/people/figures/vulva/dc1/` (written by the gate when
`VULVA_DEPTH_WRITE=<dir>` is set, so they are reproducible):

- `dc1-clit-before-after.png` — 400² class map ×2, left pre-occlusion,
  right composed. The left is banded magenta/red at the footprint rim and
  orange where the bed wins inside; the right is 100 % teal layer on the
  footprint, beige skin outside. (1600×800 plus 20 px divider.)
- `dc1-clit-before.png`, `dc1-clit-after.png`
- `dc1-closeup-before-after.png`, `dc1-closeup-before.png`,
  `dc1-closeup-after.png`

Colour legend is the table above. The block-shaped footprint (rectangular
teal region) is still the separate visual-acceptance defect of the final
review; this pass only closes the depth-composition claim.

## Pre-existing failures at `5c21c9ce` (fixed here so the gate set is green)

Running the suites at the branch tip exposed two failures that were not
caused by this pass:

1. `vulva_mesh_measure::built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside`
   flaked: the seat check did `g.grid_ids.iter().step_by(7)` on a `HashSet`,
   whose iteration order is randomised per process. Repeated runs at the same
   commit gave 0.074 mm, 0.397 mm and 0.739 mm (threshold ≤ 0.5 mm). Fix: scan
   the whole grid set (the true nearest vertex is deterministically 0.074 mm).
2. Lib test `pelvic::tests::female_rim_is_flush_and_the_male_layer_is_closed`
   assumed pre-compaction raw grid indices (`vi < 121*161`, `v >= 121*161`).
   After `5c21c9ce` compacted layer vertices and exported `grid_map`, it
   compared a filtered set against the full perimeter and failed. Fix: build
   the perimeter and grid-id set through `g.grid_map`.

These are test-only fixes (no production geometry/behaviour change).

## Gates (run on this worktree, release, test-threads=4)

- new `vulva_depth_composition_gate`: **3 pass**
- existing `vulva_layer_occlusion_gate`: **3 pass** (core 0, boundary 0)
- `vulva_mesh_measure`: **22 pass / 0 ignored**
- `people`: **30 pass**
- `perineum_anus_gate`: **8 pass**
- `pelvic_pose_coupling_gate`: **2 pass**
- `skin_bed_seam_gate`: **1 pass**
- `crotch_front_resurface_gate`: **2 pass**; `crotch_resurface_gate`: **2 pass**
- foreplay-people lib: **27 pass / 2 ignored**
- Vulva/people gate totals: 22 mesh + 3 occlusion + 8 perineum + 30 people +
  2 pose + 1 seam + 4 crotch + **3 new depth-composition** = **73 active
  tests, 0 failed**.

## Remaining

- Visual acceptance is unchanged and still NO (block plates, porthole
  introitus, stacked tiles — `vulva-final-visual-review.md`). This gate only
  proves the depth-composition half: no base skin competes with the layer.
- The layer footprint is a rectangle (the sheet boundary); shape/scale was not
  addressed here.
- The gate uses the rest pose and the `Person::mesh` rest-skin path (same as
  `vulva_layer_occlusion_gate`); animated/pose variants and other seeds were
  not measured.
