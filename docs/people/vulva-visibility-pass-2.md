# Vulva visibility pass 2 — exact boundary clipping

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-boundary-occlusion` (base
`f4930bb9`, pass 1 composed candidate, all gates green). No push. No change
to the authoritative skin, bones, weights, layer positions or pose: the clip
geometry is **render-only**, generated in `Person::mesh` (and mirrored by the
`vulva_review` Scene builder).

## What changed

- Pass 1 hid only **whole** lower triangles under the sheet; a triangle that
  straddled the footprint boundary could not be hidden without opening a hole,
  so a ≤14 mm duplicate fringe stayed (band duplicates 21.9 %, full-window
  layer-won-with-other-surface 14.6 %).
- New `PelvicAnatomy::occlusion_mask` returns `{ hidden, clips }`:
  - `hidden` is exactly the old whole-triangle 13-sample list
    (`occluded_triangles` is now a wrapper on it → every existing count/test
    is unchanged: seed-12 fixture bed 1,318 / base 16 hidden, perineum 0).
  - `clips` covers the remaining boundary-straddling triangles (seed-12
    fixture: bed 183 clips → 2,170 barycentric sub-triangles; base 34 clips →
    3,589 sub-triangles). Each part is a triangle of barycentric weights on
    the original triangle.
- The clip is geometric, not a proximity heuristic. For each clipped triangle:
  1. subdivide its xy projection to ≤2.5 mm leaves (4-way midpoint splits);
  2. per leaf, take every sheet triangle whose xy bbox overlaps, clip that
     sheet triangle to the front-side depth window `|z_sheet − z_surface| ≤
     18 mm` (a linear slab), giving a convex coverage polygon;
  3. subtract each convex coverage polygon from every remaining convex cell
     (`P \ C` as disjoint convex pieces, exact 2D half-plane clipping in f64);
  4. fan-triangulate the kept cells and convert their xy vertices back to
     barycentric weights on the original triangle.
  So covered area is removed exactly at the sheet boundary; uncovered area is
  kept exactly (no sampling gaps). `occlusion_mask` shares the same x-binned
  front-most-z `SheetLookup` as the old mask.
- `Person::mesh`: seam/body triangles in `clips` are not drawn; the dense
  anterior-bed triangles in `clips` are skipped (and skipped in normal
  accumulation); the covered remainders are emitted as a new **render-only
  clip block after the dense beds and before the layer** (layer stays the
  last, `pelvic.vertex_count()`-sized block). New vertices interpolate
  position, smooth normal, UV and colour on the original triangle by the
  barycentric weights; `source` is the anchor of the largest weight.
  `person.skin`/bones/weights/layer arrays are untouched.
- `vulva_review`: mirrors the same mask + clip emission (clip vertices after
  the layer block; `VR_LAYER_ONLY` range-filtered, so diagnostics stay exact).
- Tests: gate now has a third test `boundary_band_has_no_duplicate_coverage`
  (360² half-step-sampled rays inside the footprint, outside the 14 mm eroded
  core). `people.rs` toggle test and `vulva_mesh_measure` layer-offset were
  updated for the new render-only block (layer is now located as
  `mesh.positions.len() − pelvic.vertex_count()`).

## Numbers (seed-12 female fixture, rest pose, `Person::mesh`)

| census | before pass 1 | pass 1 whole mask | after clipping |
|---|---:|---:|---:|
| core, 14 mm eroded (9,597 rays) dup | 1,768 | 0 | **0** |
| boundary band (90,118 rays) dup | 50,645 (56.20 %) | 19,758 (21.92 %) | **0 (0.000 %)** |
| band rays with layer only | — | — | 90,096 |
| band rays where lower surface is gone | — | — | 22 |
| band rays with no surface (hole) | — | — | **0** |
| outside-footprint samples (13,963) that lost their lower surface | — | 0 | **0** |
| perineum-bed triangles occluded | — | 0 | **0** |
| clip triangles wholly in footprint / aperture overlap | — | — | gate asserts 0 overlap |

Band = inside the sheet footprint but not in the 14 mm eroded core; sampled
360² at cell centres (the straight sheet boundary column lies exactly on the
endpoint grid: closed on both sides → measure-zero duplicates, so cell-centre
sampling avoids that artifact). The old gate's core numbers are identical
(9,597 rays, 0 dup, 9,597 layer-only) and outside-rim holes remain 0.

## Renders (`docs/people/figures/vulva/vis2/`, same 21 cameras as vis1)

Diff vs pass-1 `vis1` (same clip, same pose, RGB pixels):
`vr14-closeup-front` 352,742 / 1,960,000 (18.00 %),
`vr14-closeup-three-quarter` 17.58 %, `vr14-low-front` 18.33 %,
`vr14-under` 18.48 %, `vr14-open-front` 17.98 %, `vr14-open-under` 18.47 %,
`vr14-open-three-quarter` 17.90 %, `vr14-clit-zoom-front` 6.71 %,
`vr14-clit-zoom-three-quarter` 6.39 %, `vr14-clit-zoom-under` 6.73 %,
`pb1-perineum-under` 2.46 %, `vr14-closeup-lateral` 1.44 %,
`vr14-natural-front` 0.76 %, `vr14-perineum-under` 0.72 %,
`vr14-clit-zoom-lateral` 0.43 %, `pb1-natural-rear` 0.02 %;
all anus closeups/rear, `pb1-anus-under`, `pb1-natural-under` and
`vr14-perineum-rear` are byte-identical.
`vis2-closeup-before-after.png` = left vis1, right vis2 (900×900 each).

The change is the removal of the duplicate rim band: the pass-1 whole-mask
fringe (the lower surface interleaving/winning near the footprint edge) is
gone and the layer owns the footprint right up to its boundary.

## Gates (all run on this worktree after the change)

- `people` **30** pass
- `vulva_mesh_measure` **16** pass / 5 pending ignored
- `perineum_anus_gate` **5**; `pelvic_pose_coupling_gate` **2**;
  `skin_bed_seam_gate` **1**; `crotch_front_resurface_gate` **2**;
  `crotch_resurface_gate` **2**
- lib **27** pass / 2 ignored
- `vulva_layer_occlusion_gate` **3** pass (2 old + new boundary-band test)

## Remaining

1. Clip normals are interpolated from the pass-1 smooth normals (already
   computed without the clipped bed triangles); a recomputed normal on the
   clipped boundary could differ sub-mm in shading — visual check of vis2.
2. Layer's own broad tonal plates (bind-frame) untouched (separate task).
3. The `occluded_triangles` compatibility wrapper rebuilds the lookup twice
   if callers also ask for `occlusion_mask`; `Person::mesh` only uses the mask.
