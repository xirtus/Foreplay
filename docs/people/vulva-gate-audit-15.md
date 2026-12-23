# Vulva gate audit 15 — re-baselined on the integrated pass-19 tree

**Re-registered anchors (8ce9eeb7): see `docs/people/vulva-gate-audit-16.md`.**

**Mode:** ENGINE R&D. **Branch:** `codex/genny-gate-audit-2`, from
`codex/genny-master-merge` @ **8e37b86d** (pass 19 merged with the gate audit
and master). **No core anatomy changed.** Only
`crates/foreplay-people/tests/vulva_mesh_measure.rs` and this report.
Previous audit: `docs/people/vulva-gate-audit-14.md` (pass-12 base).

Pass 17–19 deliberately retired several pass-12 shapes: single central mound
(pass 17), smooth-step mound with global-max gate (pass 18), state-driven
aperture and a contracted throat (pass 19). Three active gates of the pass-12
audit consequently failed on the merged tree (clitoral relief bbox 0.00215 ×
0.0112 h, aspect 5.23, 69.7 mm²; minora ridge 5 rows, span 1.45‰, prominence
0.33‰; deepest throat no longer = canal station-1 ring). They were
**reclassified against the calibrated visual-review targets** (vr14:
`docs/people/vulva-visual-review-14.md` and
`figures/vulva/vr14-measurements.json`), not loosened: old targets are declared
stale with the quote that retires them, and the new measurements are cited.

## Disposition of the stale pass-12 gates

| pass-12 audit gate | disposition at pass 19 |
|---|---|
| `built_mesh_clitoral_relief_envelope_is_measured_on_the_render_mesh` (3.2×12.7‰ bbox target) | **retired.** vr14: the 6.5×13.9‰ / 13.66‰ envelope is the *whole complex* (not a hood) — "discard 6.8×13.66‰ as a hood target". Replaced by `built_mesh_single_mound_depth_profile_matches_reference` (vr14 calibrated mid−side: 6.7 / 4.4 / 1.7 / 8.0 mm at z = 0 / +4 / +8 / −4 mm, ±0.35; pass-18 people gate) plus the vr14 midline rule. Measured 6.60 / 4.38 / 1.73 / 8.05 mm — **passes**. |
| `built_mesh_minora_ridge_is_measured_independently_of_majora` | made **pending** (`pending_built_mesh_minora_ridge_is_measurable`). The pass-12 5.6‰ constant target is stale; the vr14 calibrated thin-lip target is length 9.0–9.6‰, free-edge width 1.1–1.7‰, crest half-spacing 4.0 mm. The independent ridge measurement finds only 5 rows, span 1.45‰, prominence 0.33‰, FWHM 0 mm — pass-18's low lip gaussian alters the groove floor but creates no resolvable ridge. **Not verified.** |
| `built_mesh_introitus_is_a_real_open_tube_aligned_to_the_canal` | **updated** to vr14 "no flare": deepest throat ring ≤1.15× cut width. The "deepest ring == canal station-1 ring" assertion is retired (pass 19 scales the visible ring by 0.649); centre-on-axis, open tube, seam size and seam centre stay. Measured 1.079× width / 1.08× height, centre 0.000 mm off axis — **passes**. |

Calibrated targets now promoted to active gates (pass 19 state):

| new active gate | measured | target |
|---|---|---|
| `built_mesh_single_mound_depth_profile_matches_reference` | 6.60 / 4.38 / 1.73 / 8.05 mm; central-band imax 60 at all four rows | 6.7 / 4.4 / 1.7 / 8.0 ±0.35 (vr14) |
| `built_mesh_midline_is_1_5mm_forward_in_the_clit_window` | 0/14 rows fail (z ∈ [−4,+4] mm) | midline − max(z at x=±4 mm) ≥ 1.5 mm every row |
| `built_mesh_state_controls_open_a_real_aperture` | seam 10.468×6.637 → 19.904×12.610 mm; bbox-area ratio **3.61×**; loops [560,58]→[560,110]; aperture_triangles 3→8; open-state midline window 0/14 fail | open/neutral area ratio ≥2 (vr14); midline rule must survive |
| `built_mesh_throat_does_not_flare` | **1.079×** cut width (was 1.66×) | ≤1.15× |

Removed as stale: `pending_clitoral_relief_survives_the_open_state` (its 10‰
height target was the retired pass-12 relief bbox; the open state now measures
0.0022×0.0102 h of that obsolete component and the calibrated midline window
passes in the open state, which the new state gate asserts). The old
`pending_state_controls_open_a_real_aperture` ignore is gone (now active); a
separate pending gate keeps the still-unmet neutral-slit target.

## Remaining pending gates at pass 19 (9; all fail with numbers)

| pending gate | measurement |
|---|---|
| `pending_built_layer_has_no_unreferenced_vertices` | **126** of 19 655 appended verts unreferenced |
| `pending_built_layer_winding_is_consistent` | **116** inconsistent-winding interior edges (was 99 at pass 12; pass 19 grew the throat to 2×58=116 ring verts) |
| `pending_built_layer_has_no_self_intersections` | **149** non-adjacent triangle pairs (was 127); all at the collar/throat |
| `pending_collar_has_no_backfaces` | **60** collar/throat detail triangles back-facing (was 85; vr14 target 0) |
| `pending_global_row_max_is_the_midline` | **13/14** clit rows have global max at \|x\| = 8.6‰ (the majora shoulder), not the midline; pass-18's gate only takes the max over columns 48..=68 |
| `pending_neutral_aperture_is_a_closed_slit` | neutral seam width **10.47 mm**, vr14 closed-slit target ≤1.5 mm |
| `pending_clitoral_hood_has_an_overhang_and_covers_the_glans` | 0.00 mm² front double-hit, 0.1 % back-faced clit-window grid tris (target ≥8 mm², ≥20 %) |
| `pending_built_mesh_minora_ridge_is_measurable` | 5 rows / 1.45‰ span / 0.33‰ prominence / FWHM 0 (target 9.0–9.6‰, 1.1–1.7‰) |
| `pending_external_anus_and_perineum_exist` | 0 layer verts in the anal disc (anal tet centroid y .7793; nearest 15.93 mm) |

## Second stale gate found in the merged `people.rs`: pass 19 broke its own old state gate

`cargo test -p foreplay-people --test people` on the merged tree (before this
branch's fix) was **25 passed / 1 failed**:
`pelvic_state_controls_are_bounded_and_keep_the_geometry_clean` asserted the
female boundary vertex count was unchanged after `labial_spread=vestibule_open=1`
(670 vs 618). Pass 19 intentionally grows the throat boundary 58→110 verts, so
that assertion is stale. Fixed test-only, structurally: after the state the grid perimeter is still
exactly the 560-vertex outer rim, and every other boundary vertex is an
appended throat vertex (no grid hole). (Per-vertex count
equality is not a requirement once the aperture opens; the pass-19 gate
`introitus_state_scales_real_aperture_and_throat_contracts` locks the 618→670
growth.) After the fix that test passes.

## Pass-19 measurements (built `Person::mesh`, woman seed 12, 1.66 m, h=1.6634305)

- neutral mound depth (built mesh): 6.60 / 4.38 / 1.73 / 8.05 mm at z=0/+4/+8/−4;
  calibrated midline window 0/14 rows fail. Open state depth: 5.94 / 4.10 /
  2.08 / 7.15 mm, midline window still 0/14 (the neutral depth target is not
  asserted in the open state).
- neutral seam 10.468×6.637 mm, throat ring 1.079× (≈11.30 mm wide);
  open seam 19.904×12.610 mm, open throat ring 21.478×12.133 mm; state ratio
  3.61×; boundary loops [560,58] → [560,110]; aperture_triangles 3 → 8.
- topology unchanged in the rest state: 19 655 allocated / 19 529 used verts
  (126 unused), 38 440 tris, 618 boundary edges, 0 non-manifold edges, 2
  loops; rim flush median 0.178 / max 0.195 mm; axial canal ray first hit
  230.78 mm (host only 0.148 mm); no anus.
- Overhang 0 mm² / 0.1 % back-facing (no shell yet).
- Not re-probed in mutations this pass (no core geometry changed by this
  commit); the pass-12 mutation matrix in audit-14 still applies to the
  unchanged height-field machinery.

## Test results on this branch

```
cargo test -p foreplay-people --test vulva_mesh_measure
  → 10 passed; 0 failed; 9 ignored
cargo test -p foreplay-people --test vulva_mesh_measure -- --ignored --nocapture
  → 0 passed; 9 failed (every pending gate fails with its measured number)
cargo test -p foreplay-people --test people     # after the stale state gate fix
  → 26 passed; 0 failed (was 25 passed / 1 failed on the merge tip)
cargo test -p foreplay-people --lib             → 13 passed; 2 ignored
cargo test -p foreplay-anatomy --test pelvic_system → 4 passed
```

## Honest notes / residual blind spots

- The pass-18 "global imax == 60" is only a max over the 48..=68 column band;
  the real global row max is still the majora shoulder at x ≈ ±8.6‰ (14.3 mm),
  13/14 clit rows. The vr14 addendum target (global max within 2.5 mm and
  ≥0.7 mm above the ±7 mm shoulder) is still unmet and is a pending gate.
- The pass-18 thin minora lips do not produce a resolvable ridge in the built
  mesh (independent prominence detector). The calibrated 9.0–9.6‰ length
  target is therefore not verified; the pass-18 doc's "thin minora lips
  restored" is a formula claim only.
- Neutral introitus is still a 10.47 mm hole (not the reference closed slit),
  and the collar still has 60 back-facing detail triangles + 116 winding
  inconsistencies + 149 self-intersections; these grew with pass 19's larger
  state ring and remain blockers.
- The pass-12 audit's active topology/symmetry/pose/rim/anatomy gates still
  pass unchanged on this tree (except the three rewritten above).
