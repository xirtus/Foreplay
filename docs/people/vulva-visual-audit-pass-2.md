# Vulva visual audit pass 2 — where the blotchy shading comes from

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-visual-2` @ `c906e454`
(worktree `.../fp-engine/.worktrees/genny-vulva-visual-2`). **No source change**
— docs/evidence only. Not pushed.

**Verdict up front.** The blotchy, faceted shading in the composed close-up is
**not** a `Person::mesh` normal-recompute failure and **not** introduced by the
round-7 merge of the hood / perineum bed / anterior bed. It is a pre-existing
property of the **pelvic layer** (the 121×161 height-field sheet): its surface is
piecewise across **host-triangle bind blocks**, and the dense skin-bed / body
skin under it is left in the depth buffer, so where the layer's height field is
low the *other* surface wins the z test in large patches. The shape is still far
from the reference; top-3 changes below.

## Method (all renders from the current worktree)

Rebuilt `cargo build --release -p foreplay-people --example vulva_review` against
the shared target. A fresh run of the unmodified example reproduced **21/21**
`compose1-*` PNGs **byte for byte**, so the baseline is exactly the current
candidate (`vr14-closeup-front` 1400×1400, span `0.06 h`, azimuth 0°, elev 2°).

Diagnostics used a scratch copy of that example (deleted again, not committed)
with env switches: `VR_NO_LAYER`, `VR_NO_BED`, `VR_NO_PBED`, `VR_FLAT`
(face normals), `VR_BED_RED`, `VR_USE_LAYER_NORMALS` (use the
`PelvicLayer::place` normals, i.e. the `Person::mesh` path), plus class-map and
census probes in the same close-up camera. Evidence crops are in
`docs/people/figures/vulva/audit2-closeup-*.png` (crop = 900×700 of the
1400² close-up at offset (250,450); `audit2-closeup-base-crop.png` is the
unmodified baseline at 2×).

## 1. It is the layer, not the appended beds / hood / perineum

| render (same camera, same clip) | what is in it | result |
|---|---|---|
| baseline `compose1-vr14-closeup-front.png` | base + anterior bed + perineum bed + layer | blocky |
| `audit2-closeup-nolayer.png` (`VR_NO_LAYER`) | base + both beds, **no layer** | smooth dish, **no blocks** |
| `audit2-closeup-layeronly.png` (`VR_NO_BED` + `VR_NO_PBED`) | base + **layer only** | blocky, same blocks |
| `VR_NO_BED` alone (layer + perineum bed) | | blocky |
| `VR_NO_PBED` alone (layer + anterior bed) | | blocky |
| `audit2-closeup-bedred.png` (`VR_BED_RED`, anterior bed red) | | blocky patches are **bed** where the layer dips behind it |

So removing the anterior or perineal bed does not remove the blotches, and
removing the layer removes them. The round-7 hood/perineum merge is not the
trigger; the layer was already blocky in the pre-merge `uc3-closeup-front.png`.

## 2. It is not the welded / recomputed normals

* `smooth_normals()` in the review renderer (position-welded, 0.05 mm key) over
  the whole composed scene was compared per-vertex against the layer normals
  `PelvicLayer::place` returns (these are what `Person::mesh` appends):
  **19,623 / 19,649 vertices agree within 2°**, 0 between 2–40°, and the 26
  differences are exactly the 26 *unreferenced* aperture-interior grid verts
  (renderer `[0,0,0]` vs `place` fallback `[0,0,1]` → 90°). No triangle uses
  them.
* Rendering with those `place` normals (`VR_USE_LAYER_NORMALS`) changes the
  close-up by **2 pixels, max delta 1/255** — pixel-identical to baseline
  (`audit2-closeup-layernormals.png`).
* `audit2-closeup-flat.png` (`VR_FLAT`, face normal per triangle) shows the
  **same large rectangular patches** as the smooth render.

Conclusion: the "visible welded normals" recompute is intact; there is no normal
seam / vertex-normal split introduced by the appended geometry. The normals are
faithfully reporting a surface that is genuinely creased/faceted at block
boundaries.

## 3. Real geometry: the layer is bound in 26 host-anchor blocks

* The 121×161 grid (19,481 verts) has only **26 distinct host anchors**
  (`PelvicLayer::anchor_vertex`); the largest groups hold
  1,992 / 1,443 / 1,431 / 1,430 / 1,337 / 1,328 verts.
* Anchor runs along grid rows break on **vertical lines**, e.g. row 80:
  cols 0–19 | 20–43 | 44–75 | 76–100 | 101–120, world x ≈
  −35.8..−23.9 | −23.9..−9.5 | −9.5..+9.5 | +9.5..+24.4 | +24.4..+35.8 mm.
  In the close-up these are screen x ≈ 114 / 317 / 583 / 790 (crop coords) —
  the exact positions of the big vertical block edges in
  `audit2-closeup-base-crop.png`. (row 40/60/100/120 show the same partition
  offset by a few columns.)
* `PelvicLayer::place` puts every vertex in the frame of *its* host triangle
  (`b.tri`: e1/e2/normal + per-triangle stretch `s = sqrt(area2 / rest_area2)`).
  Across an anchor-run boundary the frame changes, so the sheet's tangent
  jumps — C0 but not C1. That is the faceting; flat shading proves it is
  geometry, not shading. The bind partition, not round 7, is the origin.

## 4. Real visibility bug: a second surface competes under the layer

`Person::mesh` hides only `pelvic.aperture_triangles` (plus the bed-replaced
coarse body tris). The anterior bed and the remaining body skin under the
whole layer footprint are **not** hidden, so wherever the layer height field is
≤ the bed/body the other surface wins the z test.

Pixel class census, baseline close-up 1400² (winner = nearest of base / anterior
bed / perineum bed / layer):

```
wins: base 627,571 | bed 585,743 | perineum bed 1 | layer 746,685
layer winners with another surface within 1 mm : 329,917  (91,699 base + 238,218 bed)  = 44 %
bed winners   with layer within 1 mm            :  24,275
depth gap of the losing surface (<.02 <.05 <.1 <.3 <1 <3 mm):
    1,397 | 2,481 | 4,988 | 252,573 | 92,753 | 199,450
```

252,573 pixels have the losing surface only 0.1–0.3 mm behind the winner —
classic z-fight, in coherent axis-aligned patches. `audit2-closeup-classmap.png`
(red=base, green=bed, grey=layer) shows those patches, and
`audit2-closeup-bedred.png` shows exactly those patches turning red in the
composed render. This is a hidden-triangle-list / duplicate-surface bug in the
composition; it is pre-existing (the bed was already under the layer) but it is
a real contributor to the composed close-up blotchiness.

**Where the fix would go (not made here):** either rebind the layer grid in a
continuous param frame (or subdivide the host bind so the frame varies smoothly
inside each host triangle), and clip/hide bed + coarse base triangles under the
layer footprint, not only the aperture. Both are non-trivial geometry changes;
not attempted inside the audit's timebox because they must not disturb the 15
active gates without a fresh measurement pass.

## 5. Shape against the reference

Reference renders (`.../genny-anatomy-proof/vulva-review-14/renders/`,
`vicky-clit-zoom-front.png`, `mandy-clit-zoom-front.png`,
`vicky-front-tight.png`): soft central mound; two soft ±4 mm grooves into thin
minora; small glans under a smooth inverted-V prepuce whose wings taper into
the minora; narrow introitus; perineum/anus reading as pucker.

Current `compose1-vr14-closeup-front.png` / `natural-front` / `open-front` /
`pb1-anus-closeup.png`: the mound is a **rectangular plate** with visible
vertical/horizontal boundary ledges; no minora ridge at all; the hood is an
**inverted trapezoid flap/shelf** with a bright horizontal top edge and a
hole-like undercut, not a drape; the introitus is a **wide horizontal slot**
(neutral 10.42 × 1.27 mm) with a rectangular lower skirt; the anus close-up
shows no readable pucker (a couple of crease spikes only). Not accepted.

### Top 3 concrete changes (ranked)

1. **Thin minora as raised folds + a real hood drape.** Build paired thin
   ridges (~4 mm off midline) rising from the fourchette beside the slit and
   merging into the prepuce wings; retaper the hood (overhang gate already
   19.28 mm²) from the flat trapezoid into a curved inverted-V drape so its
   lower edge is a soft free edge, not a shelf. This is the largest shape gap.
2. **Remove the block shading before more shape tuning.** (a) Rebind the layer
   grid in a continuous frame (or subdivide host binds) so the 26-anchor
   tangent jumps disappear; (b) hide/clip the anterior bed and coarse base
   triangles under the layer footprint (not just the aperture) so only one
   surface renders. 44 % of layer pixels currently have a competing surface
   within 1 mm and 0.1–0.3 mm gaps dominate.
3. **Taper the layer rim and narrow the introitus.** Blend the sheet boundary
   to zero offset / the bed (kill the rectangular apron + horizontal ledges),
   make the neutral aperture a narrow vertical slit (target ≤1.5 mm), and give
   the perineum a readable pucker rather than the current faint crease.

## Remaining / limits

* Did not establish which earlier commit introduced the per-host bind (it is
  the layer's existing design: `mid-line` bind + per-host frame), only that it
  predates the round-7 merge (pre-merge `uc3-closeup-front.png` is blocky too).
* Did not attempt the bind remap / hidden-triangle fix; it needs a gate re-run.
  The 15 active mesh gates are unchanged and were not re-run by this audit
  (no source change).
* Scratch probe was deleted; the only committed files are this doc and the
  `audit2-closeup-*.png` evidence crops.
