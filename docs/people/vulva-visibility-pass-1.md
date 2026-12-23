# Vulva visibility pass 1 — one surface under the pelvic layer

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-visibility` (base
`625e2c7c`, composed candidate, all gates green). No push. No geometry,
topology, weights, normals-recipe or pose change: only whole triangles are
removed from the visible index list.

## What changed

- `PelvicAnatomy::occluded_triangles(positions, tris)` (`pelvic.rs`): x-binned
  front-depth / xy footprint test over the 121×161 height-field **sheet**
  triangles (the collar/throat is excluded, so the introitus cut is not
  treated as sheet coverage). A triangle is occluded only when **its whole
  xy projection** is covered by sheet triangles and its z stays within an
  18 mm front-side window of the sheet at 13 samples (3 vertices, centroid,
  quarter points of the 3 edges). The front-most sheet z is used because the
  hood y-wave can fold the sheet in xy. Whole triangles only → hiding can
  never open a hole where the sheet has no coverage. The 18 mm window keeps
  posterior/underside skin (≥22 mm behind) and the perineum bed untouched.
- `Person::mesh`: applies the mask to the coarse `Basis` triangles and to the
  anterior `SkinBed` triangles; the bed's normal/append mask (`bh`) includes
  the occluded bed triangles (visible normals stay consistent). The bed's
  `hidden` coarse-body replacement list is unchanged. The existing
  `aperture_triangles` / aperture-hidden bed lists still keep the introitus
  hole open.
- `vulva_review`: its Scene builder mirrors the same mask so the close-up
  renders the composed mesh that `Person::mesh` returns.
- `tests/people.rs`: the layer toggle contract test now accounts for the
  newly hidden bed/body triangles.
- New gate `tests/vulva_layer_occlusion_gate.rs` (2 tests):
  - `layer_core_has_no_duplicate_coverage`: samples 9,597 rays (180² grid,
    14 mm-eroded layer core) on the **actual `Person::mesh`** index list;
    before the mask 1,768 of them had a layer and a lower surface within
    1 mm, after **0** (all 9,597 layer-only).
  - `occlusion_is_conservative_outside_the_footprint_and_on_the_perineum`:
    every hidden triangle is wholly in the sheet footprint and not an
    aperture-hidden triangle; the posterior perineum bed yields **0**
    occluded triangles; 13,963 sampled points outside the footprint that
    had a lower surface before still have one after → **0 holes**.

## Numbers (scratch 700² orthographic closeup-window census, +z, rest pose)

Same proxy as the audit's pixel class census; it reproduces the audit's
headline exactly before the fix (44.0 %).

| metric | before | after |
|---|---:|---:|
| layer-won px | 189,750 | 198,107 |
| layer-won px with another surface within 1 mm | 83,541 (44.0 %) | 28,958 (14.6 %) |
| any surface with both layer+lower within 1 mm | 89,416 (18.2 %) | 30,214 (6.2 %) |
| bed-won px with layer within 1 mm | 5,875 | 1,256 |
| bed-won px | 148,168 | 139,811 |
| base-won px | 151,868 | 151,868 |
| holes (no visible surface) | 0 | 0 |

Hidden: **1,318 / 3,584 anterior-bed triangles**; 16 coarse base candidates
(already hidden by `bed.hidden`; no visible base triangle is newly hidden);
**0 perineum-bed triangles**. In the composed mesh the bed alone loses
1,318 triangles (2,266 of 3,584 remain).

**Residual.** The remaining duplicates are the whole-layer-boundary band
(≤14 mm from the footprint edge in this pose): a straddling triangle is
partly under the sheet and partly over uncovered skin; hiding it would open
a hole where the sheet has no coverage, which the contract forbids. In the
eroded core (margin 14 mm) duplicates are **0**. Eliminating the rim band
needs clipping/subdivision or a renderer-level clip, not index hiding.

**Render verdict.** `docs/people/figures/vulva/vis1/` (all 21 current
`vulva_review` captures; same camera/clip as `compose1-*`) and
`vis1-closeup-before-after.png` (left `compose1`, right `vis1` 900×700 crop).
The interleaved bed-win / z-fight patches inside the layer are gone; the
layer's own bind-frame block facets remain (separate agent's problem) and
now read as the single surface. Close-up front changed 147,572 px (7.5 %).
Anus closeups/rear and `vr14-perineum-rear` are byte-identical; the under /
rear-low views change where the hidden anterior bed was previously the
nearer surface from below (the layer sheet now owns that footprint from
every direction).

## Gates (all run on this worktree after the change)

- `people` **30** pass
- `vulva_mesh_measure` **16** pass / 5 pending ignored
- `perineum_anus_gate` **5**; `pelvic_pose_coupling_gate` **2**;
  `skin_bed_seam_gate` **1**
- `crotch_front_resurface_gate` **2**; `crotch_resurface_gate` **2**
- lib **27** pass / 2 ignored
- new `vulva_layer_occlusion_gate` **2** pass

## Remaining

1. Boundary-band duplicate fringe (see above) — invisible to the core gate;
   requires triangle clipping or accepting a 14 mm margin.
2. Layer bind-frame continuity (26 host anchors → facet blocks); deliberately
   untouched here.
3. Under/rear-low views now show the layer where the hidden anterior bed
   used to win; no hole and no gate change, but a visual-review follow-up.
