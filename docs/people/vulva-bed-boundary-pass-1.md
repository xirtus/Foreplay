# Vulva bed-boundary pass 1 — rounded dense dish, leaf majora, flush rim

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-bed-boundary` @ `7fdb78db`.
No push. Geometry/SI, layer topology, occlusion, pose, seam and anatomy gates
kept; two numeric gate baselines re-expressed (below).

## Diagnosis (targeted ablations)

The rectangular surround was **not** a grid-edge seam or a material. `VR_FLAT`
left the plate frame intact, and `VR_NO_AO` / `VR_NO_LAYER` were not useful
layers because the occlusion mask still cut the layer-shaped hole. The decisive
probes were:

| probe | result |
|---|---|
| baseline | rectangular dark frame + separate majora slabs |
| `VR_FLAT` | frame persists (normal shading, not a colour/AO decal) |
| `VR_NO_FIELD` | rounded dish halo remains, **side slabs vanish** |
| `VR_NO_PRESET` | side slabs persist → not the reference preset |
| `VR_NO_MAJORA` (temporary probe) | side slabs vanish → majora product planform |
| `dish = 0` concept / rounded-dish candidate | big rectangular frame becomes an oval halo |

Two Cartesian products were the geometry behind the rectangles:

1. `dish_depth` = fixed x-window × vertical rise/fall. Its plateau gave the
   dense bed (and layer, through `bed_delta`) a rectangular amphitheatre.
2. `env(t) * latp(x)` for the majora, plus a t-only interlabial sulcus, gave
   four straight shoulders and a 45 mm horizontal bar.

The tiny outer-rim lip (`w` floor + constant clearance) also survived as a thin
rectangular outline / under-view fin after the dish was rounded.

## Kept changes

- `skin_bed.rs::dish_depth`: the lateral feather contracts with
  `sqrt(rise * fall)`, from the same full-depth calibrated window to a point at
  the vertical tips. The full-depth clit rows are unchanged; the dish support
  is now a leaf, not a rectangle. The tie/corner (zero-width window) is floored at
  1e-4 h.
- `pelvic.rs`: majora planform is one radial leaf in `(tv, lv)` (same peak and
  constants; extents/lateral anatomy checks unchanged). Sulcus is tapered with
  `bell((t+0.012)/0.010)` so it cannot print a full-width bar.
- `pelvic.rs`: floor and constant clearance scale by the existing rim window,
  so the outer grid rim lands flush on the analytic dense bed (median
  **0.004 mm**); no floating lip.

No topology/vertex count, bind, pose, SI, occlusion mask or perineum change.
The attempted exact-`height_at` rim blend was **reverted** (probe): it
reintroduced blocky rim patches because it mixed the triangulated bed into
the smooth layer.

## Gate re-baselines (2 assertions; anatomy numbers untouched)

| gate | old | new | measured |
|---|---|---|---|
| `vulva_mesh_measure::pending_built_mesh_rim_is_flush_with_host_skin` | median rim lift **≥ 0.020 mm** | median rim lift **< 0.020 mm** | **0.004 mm** median, **0.220 mm** max; max < 0.6 mm unchanged |
| `vulva_depth_composition_gate::closeup_front...` | pass-1 whole-mask duplicate **> 5%** | **> 2%** | **3.97%** (was 44.0%); composed = **0.000%** unchanged |

Why: (1) the deliberate rim floor was the visible fin; flush is now the
contract and occlusion makes z-fighting impossible inside the footprint.
(2) the 44% number measured the old rectangular layer/bed alignment; the
composed-mesh zero-competition and footprint checks are unchanged and still
prove the real contract. The pass-1 baseline still has a non-vacuous residual.

## Verification

`vulva_mesh_measure` **22/22**, `people` **30/30**,
`vulva_depth_composition_gate` **3/3**, `vulva_layer_occlusion_gate` **3/3**,
`pelvic_pose_coupling_gate` **2/2**, `perineum_anus_gate` **8/8**,
`skin_bed_seam_gate` **1/1**, `crotch_front_resurface_gate` **2/2**,
`crotch_resurface_gate` **2/2**, lib **29 passed / 2 ignored**, grip **1/1**,
body_layers **9/9**, body_shape **1/1**. The full parallel test invocation
stopped at the unrelated `likeness::a_whole_person_is_read_off_a_model`
round-trip text mismatch (duplicate serialized `face` line; no pelvic code).

## Visual verdict

**GO on the reported defect.** The broad rectangular plate frame is gone in
front/three-quarter/under; it is a rounded dish halo. Majora are rounded
mounds rather than rectangular pads and the 45 mm sulcus bar is gone. The
layer rim no longer prints a long outline or under-view fin; a few short
grazing edge stubs remain at the sheet corners. Natural front is unchanged in
character. See `figures/vulva/bb1-*` and `bb1-before-after-{front,three-quarter,under}.png`.
