> **Superseded by `vulva-bed-patch-pass-2.md`** (analytic C1 layer surface, gates green).

# Vulva bed patch pass 1 — dense, own-skinned anterior bed: **PARTIAL, not accepted**

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-bed-patch`
on `ac483ec8`. This is a **work-in-progress slice, committed as an attempt**:
the rectangular bench is replaced at the bed level, but the rendered result is
**not accepted** and several gates are red (listed below).

## What was built (dense skin-bed patch)

New `crates/foreplay-people/src/skin_bed.rs` (`SkinBed`, stored on
`Person::skin_bed`, built after `resurface_crotch_front()`):

1. **Select** the contiguous anterior winding block of MHR body triangles:
   `|x| < 0.036 h`, `t ∈ (-0.016, 0.028)` around the pubic landmark
   (56 host triangles, 42 host verts, 26-edge boundary loop). The boundary
   sits on **un-recessed** skin: the pass-2 recess support is strictly inside.
2. **Barycentric subdivision** 8×8 per host triangle: 1897 patch vertices,
   3584 patch triangles. Vertices are welded across host edges
   (`Key::V/E/I`), boundary-edge vertices stay exact linear combinations of
   the original boundary edges (zero offset → no crack, also in pose).
3. **Re-shape the bed**: recover the un-recessed ("natural") surface per
   vertex through `crotch::front_recess_amount()` (the pass-2 recess formula,
   now factored out of `resurface_crotch_front` and kept in lockstep), then
   subtract a smooth separable dish `dish_depth` (9.8 mm, flat in x inside
   |x|<0.014 h, rise from t −0.014 to −0.001, fall to +0.020).
4. **48-step Jacobi height diffusion** (boundary fixed) on the dense patch so
   the natural C0 kinks from the coarse triangles are softened, then a small
   post-diffusion **midline x-relief restore** (`midline_restore`, sigma 2.0
   permille) to bring the depth-profile gate back into tolerance after the
   diffusion flattened the midline.
5. **Host-triangle bind**: every patch vertex stores `(tri, bary, local,
   rest_area2)` on its parent host triangle and `SkinBed::place(skin)`
   reproduces the same rest-frame offset the pelvic layer uses
   (`bary` point + `local` in the posed triangle frame, area-scaled). Boundary
   vertices have `local = 0` and bary on the host edge → they lie exactly on
   the posed body edge.
6. **Wiring**:
   - `pelvic::female(..., bed: Option<&SkinBed>)` adds
     `bed_delta = bed.height_at(x,y) − hit.z` to the layer lift, so the
     121×161 layer is grown from the dense bed surface (not the coarse
     facets) and stays anchored through the same host binds.
   - `PelvicAnatomy::aperture_ellipse(height)` exposes the state-stretched
     introitus ellipse so consumers can mask the dense bed to the same hole.
   - `Person::mesh` hides `SkinBed::hidden` body triangles, recomputes welded
     body normals from visible triangles, adds the bed's seam face normals to
     the shared boundary welded normals so the seam shading is continuous,
     and appends the dense bed (UV/colour anchored on host vertices) before
     the pelvic layer. Bed triangles inside the (state-stretched) aperture
     are filtered by `SkinBed::aperture_hidden`.
   - `Person::rebuild_pelvic` / `add_rest_offsets` `reflow` the bed through its
     binds (`place(rest_skin)`) and pass it to the layer rebuild.
   - `vulva_review` example builds the same bed block (and has debug env
     `VR_NO_LAYER`, `VR_BED_RED`); `vulva_bed_probe` prints the lattice and
     depth profile.
   - `tests/people.rs` `pelvic_layer_rides_pose_and_toggles_like_the_hand_layer`
     updated for the bed block (vertex/index arithmetic, bed placement check).

## Gate results (on this commit)

| test | result |
|---|---|
| `people` | **27 passed, 2 failed, 0 ignored** (was 29/29) |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `pelvic_pose_coupling_gate` | **0 passed, 2 failed** (was 2/2) |

`people` failures:

- `single_mound_depth_profile_matches_reference`: the four mid-side depths
  now **6.56 / 4.62 / 1.92 / 8.09 mm** (targets 6.7 / 4.4 / 1.7 / 8.0 ±0.35 —
  all in tolerance), but at z=+8 mm the **row max is column 61, not 60**
  (`midline is not row max at z 8: imax 61`) — the diffuse + restore leaves
  column 60 and 61 within ~0.02 mm.
- `pelvic_anatomy_matches_sex_scales_with_height_and_is_clean_geometry`:
  woman 3 (1.50 m, 48 kg) has one near-degenerate aperture-rim triangle
  `[1278,1400,1399]`, area 9.3e-9 vs the 1e-8 gate (xy-collinear snap sliver;
  the new z made it just fail). Was clean on the baseline.

`pelvic_pose_coupling_gate` failures (both rim-flush assertions, line 269 rest
/ line 431 after wrap): they compare the layer rim z against the **coarse
host body** surface (`rim_p95 < 0.5 mm`). The layer now sits on the dense bed,
so on the coarse skin it is `bed_delta` (up to ~1 mm) away. The gate's host
must be redefined as the dense bed before these can pass. The wrapped
landmark-follow check itself passes (mean-y delta 31.70 mm = 1.000 of the
expected 31.70 mm, 19607 verts before and after — the reflow works).

Not yet run: `vulva_mesh_measure` active set (several depth/anchor/symmetry
gates are expected to be affected by the same retime), `body_wrap_*` gates.

Landmark anchors after the retune (`people`):
glans dz +0.03 mm, introitus dz +0.35 mm, fourchette dz +0.19 mm — passing.

## Renders (`vulva_review`, same cameras/light as `reg-vr14-*`)

- [bed1-closeup-front.png](figures/vulva/bed1-closeup-front.png)
- [bed1-closeup-three-quarter.png](figures/vulva/bed1-closeup-three-quarter.png)
- [bed1-under.png](figures/vulva/bed1-under.png)
- [bed1-clit-zoom-front.png](figures/vulva/bed1-clit-zoom-front.png)
- [bed1-open-front.png](figures/vulva/bed1-open-front.png)
- [bed1-closeup-lateral.png](figures/vulva/bed1-closeup-lateral.png)

**What the renders show / verdict: the attempt is not accepted.**

- The rectangular *step* wall is gone at the bed level: rendering the dense
  bed alone (`VR_NO_LAYER=1`) shows a continuous, smooth dished sheet (the
  big straight bench edge and side walls disappear).
- With the pelvic layer drawn the visible surface still reads as **large
  soft facets** (a centre seam, big triangular light/shade patches) and the
  top of the mound has a hole/tear at the glans–minora. Cause: the layer gets
  its z from `SkinBed::height_at`, a **bilinear sample of the dense patch
  (≈2 mm triangles)**; the 121×161 layer grid resamples those triangles so
  the layer's normals see the piecewise-linear slopes (C0 kinks at the dense
  triangle edges). Diffusing the vertex heights does not remove that: the
  interpolation itself is C0. That is the main remaining blocker.
- Hood/minora read is unchanged (still the old compressed field); no new
  undercut was attempted.

## Routes considered (≥12, quick probe / go-no-go)

1. Smooth scalar field on the existing lattice (the pass-20 route) — NO-GO:
   no rows between t −0.0035 and +0.0085.
2. Barycentric subdivision of the selected block, pure resample — NO-GO:
   keeps the bench (same shape).
3. **Subdivision + analytic dish on the dense patch (this slice)** — bed
   smooth, GO for removing the bench; layer shading still kinked (see above).
4. Subdivision + Laplacian diffusion of the dense heights — reduces fine
   stripes but the bilinear layer resample reintroduces facets (PARTIAL).
5. Analytic (non-piecewise-linear) sampling for the layer (same closed-form
   S(x,y) the bed vertices get) — next, should remove the layer kinks.
6. Bicubic / polynomial fit of the natural surface, dense = poly − dish — next
   candidate for (5); needs boundary correction.
7. Phong / PN-triangle tessellation from coarse vertex normals — considered,
   smooth normals but shape interpolation is approximate.
8. Catmull-Clark / subdivision limit surface for the block — considered,
   boundary + dish retune cost.
9. Rebuild the block as a sampled (x,y) grid from raycasts — same amount of
   work as the barycentric patch; boundary must be stitched to the lattice.
10. Replace the layer's height field by the dense grid (121×161 topology
    frozen) — rejected for this slice: would break the 121×161 layer tests.
11. Hide the layer except the mound (mask field f+shift > 0) — no shape fix.
12. Grow the vulva layer directly on the dense bed grid (no separate 121×161
    sheet) — larger refactor, later.
13. Add a thin hood / minora shells over the dense bed — not reached.
14. Use the dense bed as the raycast host of `PelvicAnatomy` (change the host
    triangle space) — larger; keep for after (5).

## Remaining blockers / next steps

1. **Layer C0 kinks** — feed the layer an analytic smooth S(x,y) (or give
   `height_at` a C1 interpolant); then diffusion + dish become visible as
   intended. This is the next single most valuable change.
2. Re-run `vulva_mesh_measure` active gates after that; retune
   `vulva_z_shift` (now `[-5.27, 1.54, -2.77]` mm) if anchors drift.
3. Re-express the pose-coupling rim-flush gate against the dense bed (the
   layer no longer rides the coarse host skin).
4. The z=+8 mm row-max column-61 tie: widen/soften the midline restore or
   add a tiny centre term.
5. The near-degenerate aperture-rim sliver on woman 3 1.50 m (area 9.3e-9).
6. Hood/minora undercut shells after the base is smooth.

## Reproduce

```
cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr-bed
VR_NO_LAYER=1 cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr-bed-nolayer
cargo run --release -p foreplay-people --example vulva_bed_probe
cargo test --release -p foreplay-people --test people
cargo test --release -p foreplay-people --test pelvic_pose_coupling_gate
```
