# Vulva continuous rest-space bind — pass 1

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-continuous-bind` @
`5c21c9ce` (candidate: vulva mesh 22/22, occlusion 3, perineum 8, people 30,
pose 2, seam 1, crotch 4). **Host block removed structurally; rest visual
block not explained by it and still present.**

## What changed

`PelvicAnatomy` now carries `host_refs`: the unique host (`Basis`) vertices
the binds reference, with their rest positions. `PelvicAnatomy::place` fits
**one global affine rest-space map** to the posed host skin (f64 least-squares
normal equations over those refs, centred for conditioning) and places every
layer vertex through it:

    x' = M (x - c) + t

There is exactly one map for the whole 121×161 footprint. No layer vertex
reads its host triangle frame, its barycentric anchor or an anchor column any
more, so the per-triangle frames cannot switch across the sheet and the
placement is affine (C∞) in rest space.

The old per-triangle frame code remains only as a fallback when the bound host
skin is *not* affine within tolerance (`residual <= 10 µm + 0.1 %` of max host
displacement). The male form and arbitrary host skins keep the old behaviour.

No change to `rest_positions`, topology, `grid_map`, anchors, tint, the height
field, the skin bed or the perineum bed. `host_bind()` is still the declared
rest coupling/diagnostic contract, but female `place()` no longer reads it.

## Measurements

Probe: `cargo run --release -p foreplay-people --example vulva_continuous_probe`
(presets vicky/mandy; 5 pose specs `hip_flex45`, `hip_flex90`, `hip_abd30`,
`combined`, `squat90` + Walk and Run at 8 phases each = 21 poses).

| quantity | vicky | mandy |
|---|---|---|
| layer host verts / sacrum-pure (w=1.0) | 61 / 61 | 48 / 48 |
| host affine fit residual, worst of 21 poses | 5.96e-8 m | 0 |
| legacy `place(rest)` error | 9.991e-6 m | 1.194e-6 m |
| new `place(rest)` error | 0 | 0 |
| new `place(pose)` vs legacy per-triangle place, worst | 9.999e-6 m | 1.194e-6 m |
| max layer displacement (run phase) | 65.75 mm | 65.65 mm |

The new-vs-legacy difference is the **same constant** (the old `place(rest)`
reconstruction error) at every pose, i.e. the legacy bind already moved the
whole layer as one rigid map; the new map merely stops paying that rounding
error. The female host bind region is one sacrum-weighted island (all 61/48
host verts weight 1.0 on sacrum), so every gated pose is a single rigid motion
and a global affine is exact there.

## Where the visual block comes from — not the bind

`place(rest)` is the identity on `rest_positions` in both old and new code
(old: ≤1e-5 m; new: 0). Every `compose5` render and the final visual review are
**rest pose**. A rest-space parameterization / bind change therefore cannot
alter those pixels except through sub-10 µm depth-tie flips.

Fresh render of this tree (`examples/vulva_review` into a temp dir) vs
`compose5`, ffmpeg PSNR:

| view | PSNR (avg) |
|---|---|
| `vr14-closeup-front` | 70.98 dB |
| `vr14-clit-zoom-front` | 73.97 dB |
| `vr14-natural-front` | 87.23 dB |

Visually identical. `docs/people/figures/vulva/cb1-closeup-front.png` (full
1400² closeup) and `cb1-block-crop.png` (crop 560,560 300×460 ×2 nearest) still
show the same stacked central tile column, the horizontal shelf band and the
rectangular outline the review flagged. **NO-GO unchanged.**

The one genuinely non-rigid host bind is the dense anterior **skin bed**
(not the layer): vicky 80 host verts → 52 sacrum-pure, 28 not,
min sacrum weight 0.000; mandy 78 → 41 pure, 37 not. Its per-triangle frames
do switch across the sacrum/femur weight boundary, which can shear/crease the
bed in pose (not at rest). Making the bed one global affine would detach its
boundary from the non-rigid host skin and break the rim/seam gates; a blended
continuous-weight field is the follow-up there. Not changed in this pass.

So the remaining rest block is in the **design height field / composed
visibility** (the earlier audit's competing-surface census), not in the bind
frame. Next probe should be `VR_LAYER_ONLY` mono closeup at this tree and the
visibility worktree's duplicate-coverage masks.

## Gates on this commit

`cargo test --release -p foreplay-people` (active sets):

* `vulva_mesh_measure` **22 pass / 0 ignored** (incl. unreferenced-vertex)
* `vulva_layer_occlusion_gate` 3, `perineum_anus_gate` 8, `people` 30,
  `pelvic_pose_coupling_gate` 2 (both Vicky/Mandy, 5 poses + Walk/Run ×8),
  `skin_bed_seam_gate` 1, `crotch_front_resurface_gate` 2,
  `crotch_resurface_gate` 2
* lib **27 pass / 0 failed / 2 ignored**

Pre-existing failure found at 5c21c9ce (unrelated to the bind, fails on a
stash of this change): `pelvic::tests::female_rim_is_flush_and_the_male_layer_is_closed`
assumed height-field vertices are raw indices `< 121*161`, stale since
5c21c9ce compacted them. The test now addresses grid slots through
`grid_map` (same fix pattern as the pose/occlusion gates); test-only edit.

## Files

* `crates/foreplay-people/src/pelvic.rs` — `host_refs`, `RestMap`,
  `rest_map`, `place` global-affine path + fallback; stale rim test fix.
* `crates/foreplay-people/examples/vulva_continuous_probe.rs` — weight
  census, 21-pose affine residual, new-vs-legacy placement probe.
* `docs/people/figures/vulva/cb1-closeup-front.png`, `cb1-block-crop.png`.
