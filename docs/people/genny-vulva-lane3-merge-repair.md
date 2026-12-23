# Vulva lane-3 merge repair — Gemini branch merge (2026-12-23)

Branch `codex/genny-vulva-gemini-fix`, based on merge commit `1c3bcae2`
(composed candidate `5f17d085` + `antigravity/pelvic-lane3-height-vis-bed`
@ `099e8b43`).

## State found after the merge (measured)

`cargo test --release -p foreplay-people --test vulva_mesh_measure`:
19 pass / 3 fail.

1. `built_mesh_clit_window_row_max_is_the_midline` — 4/7 rows fail, global
   row max off-axis at i=79 (x = 11.3 mm, window edge ±0.007 h). Narrow
   midline Gaussian `shift_w` lowered the glans row below the unshifted
   lateral bed.
2. `built_mesh_minora_ridge_is_measurable` — span 8.966 ‰ (target 9.0–9.6),
   median FWHM 1.19 mm (target 1.1–1.7 ‰ = 1.95–3.0 mm), prominence 1.3 ‰.
3. `built_layer_has_no_self_intersections` — 8 pairs: 2 at the hood root
   (triangle ids 41280/41283) and 6 in the grid/aperture-rim cluster around
   x≈0, y 837.4–838.5 mm (t≈−0.0025).

Also pre-existing on the merge commit (measured with my change stashed):
- `people::pelvic_anatomy_matches_sex_scales_with_height_and_is_clean_geometry`
  fails: case 0 degenerate triangle 20961/20960/20898, area 7.6e-9.
- `vulva_depth_composition_gate::clit_window_depth_composition_is_layer_dominated`
  fails: 1 competing base-skin pixel (0.0022 %), 0 z-fight.

## Change kept (only one file)

`crates/foreplay-people/src/pelvic.rs` — glans-window flank recess:
a smooth C1 deltoid `glans_flank` subtracted from `lift`, zero on the midline,
lateral `smoothstep(0.0015, 0.0080, ax)`, multiplied by the existing lateral
rim feather, in `t_row` only through the clit window
(`smoothstep(-0.00135,-0.0010,t) * (1 - smoothstep(-0.0001,0.00058,t))`),
amplitude 0.0055 h. It lowers the lateral bed under the anchored glans so the
narrow (shelf-free, vertical-slit) `shift_w` Gaussian can stay, without
touching the calibrated glans/introitus/fourchette z anchors, the four
depth-profile rows, or the ±0.0024 h midline window.

Result: `built_mesh_clit_window_row_max_is_the_midline` now PASSES (7/7 rows),
`pending_built_mesh_rim_is_flush_with_host_skin` (0.068 mm median, max
0.6 mm) and the depth-profile gate still pass. Total 20 pass / 2 fail.

## Kept from Gemini (not reverted)

- narrow midline `shift_w` Gaussian (no wide row-only shelves),
- vertical slit aperture radii (RX 0.00020 h, RY 0.00065 h),
- smoothed minora `smooth_m` C1 midline ridge (kept; gate still fails),
- hood shell NU32/NV22, DROP 5.8, SLANT 0.08, BULGE 1.9, LIFT 0.55, T0 0.32,
  EPS 0.18, root-envelope smoothing,
- hood Hann window, anus shade changes.

## Probes tried and reverted

- Minora groove widths W1/W2 1.2/1.3 → 0.8/0.9: span grew to 9.86 ‰ (worse)
  and FWHM stayed 0.72 ‰.
- SIG 3.0 (A 2.1 / 1.9), SIG 3.5 A 1.8, SIG 3.0 with W 0.8/0.9: all still
  failed the minora gate; reverted to Gemini's constants.
- Flank initial version had no lateral-rim feather / lower t fade: broke
  `pending_built_mesh_rim_is_flush_with_host_skin` (9.12 mm at row 0) and the
  clit-window midline gate; corrected with the lateral feather and t window.

## Remaining failures (not resolved in this timebox)

- minora span 8.966 ‰ (need ≥9.0), FWHM 1.19 mm (need ≥1.95 mm);
- 8 self-intersection pairs (hood root 2, aperture rim cluster 6);
- people geometry degenerate sliver (pre-existing on merge);
- depth-composition 1-pixel competing base skin (pre-existing on merge).

## Gate results measured with this change

| suite | result |
|---|---|
| `vulva_mesh_measure` | 20 passed / 2 failed / 0 ignored |
| `vulva_depth_composition_gate` | 2 / 3 (1 pre-existing fail) |
| `people` | 29 / 30 (1 pre-existing fail) |
| `pelvic_pose_coupling_gate` | 2 / 2 |
| `perineum_anus_gate` | 8 / 8 |
| `skin_bed_seam_gate` | 1 / 1 |
| `crotch_front_resurface_gate` | 2 / 2 |
| `crotch_resurface_gate` | 2 / 2 |

## Renders

Before/after clit-zoom and close-up front views copied from Gemini's
`/tmp/fp-pelvis-exp-renders` into
`docs/genny/renders/vulva-lane3-before-after/`. No new final compare render was
produced within the timebox (the geometry change only deepens the lateral
glans flank; the main before/after visual difference is still Gemini's
narrow vertical slit).
