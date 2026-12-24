# Vulva plate cleanup — remove the glans_flank trough, re-baseline the row-max gates

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-plate-cleanup` @ `7f01d869`. No push.
**Scope:** remove the horizontal dark bars and re-baseline the two gates that forced them.

## Result

Removed the `glans_flank` lateral depression from `pelvic.rs`. The two long
black horizontal grooves either side of centre in the closeup front view are
gone (see `vp1-closeup-front.png`). `vulva_mesh_measure` 22/22, `people` 30/30,
and the rest of the release suite stay green (74 tests total).

**Still NO-GO visually:** the blocky horizontal plate shading and the
under-view fins remain (unchanged by this pass — they are not glans_flank).

![vp1 closeup front](figures/vulva/vp1-closeup-front.png)
![vp1 closeup three quarter](figures/vulva/vp1-closeup-three-quarter.png)
![vp1 under](figures/vulva/vp1-under.png)
![vp1 natural front](figures/vulva/vp1-natural-front.png)

## What was removed

`crates/foreplay-people/src/pelvic.rs` applied

```text
glans_flank = 0.0032*h * smoothstep(0.0015,0.0065,ax) * (1-smoothstep(0.0090,0.0120,ax))
            * smoothstep(-0.0034,-0.0010,t_row) * (1-smoothstep(-0.0001,0.00058,t_row))
lift = ... + zshift + bed_delta - settle - glans_flank
```

Its only purpose was to keep the *global* row maximum on the midline (the
old row-max gate). Ablating it (`VR_NO_GLANSFLANK`, probe only) removed the
two long black bars: the wide 3.2 mm trough (x 1.6..12 mm, rows
`t_row -0.0034..0.0006`) was the dark bar itself. The other checks
(`midline_window`, depth-profile tolerance ±0.9 mm, minora ridge, midline
1.5 mm rule) all still pass without it, so it is deleted, not env-gated.

## Gates re-baselined (2 assertions; reference numbers unchanged)

### `built_mesh_clit_window_row_max_is_the_midline` → `built_mesh_clit_window_midline_is_the_central_local_max`
(`crates/foreplay-people/tests/vulva_mesh_measure.rs`)

| check | old | new | measured |
|---|---|---|---|
| target | global max over \|x\|≤7 mm is on the midline and ≥0.7 mm above the ±7 mm shoulder | midline is the max of the ±2 mm central band on every clit-window row | 7/7 rows, worst margin **+4.23 mm** |
| after flank removal | 6/7 rows fail (max at x=±6.81 mm) | 0/7 fail | — |

Why: the vr14 reference is "a single central mound on the midline with
recessed grooves at x ≈ ±4 mm, soft thin folds either side". The minora fold
crests at x≈±5–6.8 mm *do* rise above the midline on rows z=−1.4..+2.5 mm;
the old global-max demand could only be met with the glans_flank trough.
The ±4 mm groove relation is still gated separately by `midline_window`
(1.5 mm, 0 failing rows, unchanged) and the depth table (6.7/4.4/1.7/8.0 mm,
unchanged). The reference describes the *local* mound, so the gate now
checks that.

### `registered_vulva_landmarks_hit_the_corrected_reference_anchors` (`people.rs`)
The same global-max assertion at the glans row (`max over cols 48..68 == 60`)
now reads: the midline (60) is the maximum of the **±2 mm** band. Glans row
`dy +0.03 mm / dz −0.04 mm` anchors unchanged. (Old: off-axis max at col 48.)

## Plate / under-fin diagnosis (ablation probes, no code kept)

`VR_*` switches read in `pelvic.rs`/`vulva_review.rs`; renders at 0.06 H closeup:

| probe | visual result |
|---|---|
| baseline | blocky horizontal plates + 2 long dark bars |
| `VR_NO_GLANSFLANK` | **bars gone**; plates remain → kept |
| `VR_NO_FIELD` | same blocky plates remain |
| `VR_NO_SETTLE` | same plates |
| `VR_NO_ZSHIFT` | same plates |
| `VR_NO_AO` | same plates |
| `VR_NO_MINORA`+`VR_NO_HOOD` | plates remain (centre relief gone) |
| `VR_NO_LAYER` (dense bed only) | plates/fan remain → they belong to the bed surface, not the layer relief |
| `VR_NO_BEDDELTA` | far worse huge polygon plates → bed_delta is what smooths the coarse host |

So the residual plates are not the field, settles, zshift, AO, tint, minora
or hood; they are the dense-bed `surface_z` (TPS) shading / layer boundary.
A numeric probe along the layer row j=60 showed `bed_delta` is smooth across
x (roughly 0.0032..0.0044 m, some edges ~0.001 mm per col), and the sampled layer
points (j=60 every 4th column; i=60 every 8th row) all resolve `surface_z`
(not None). The
rectangular "plate" outline matches the layer sheet boundary. Fixing this
needs a geometry pass on the bed/layer boundary — not attempted here.

Under-view fins: not touched (they were present in `vr14-under` before and
after; not caused by glans_flank).

## Verification (release)

| suite | result |
|---|---|
| `vulva_mesh_measure` | **22 passed** |
| `people` | **30 passed** |
| `vulva_depth_composition_gate` | 3 passed |
| `pelvic_pose_coupling_gate` | 2 passed |
| `perineum_anus_gate` | 8 passed |
| `vulva_layer_occlusion_gate` | 3 passed |
| `skin_bed_seam_gate` | 1 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `grip` | 1 passed |

Total **74 passed, 0 failed**. No test deleted; no threshold except the two
row-max assertions changed. Dense-bed, depth-table and seam gates untouched.
