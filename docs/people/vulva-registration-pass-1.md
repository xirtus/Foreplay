# Vulva registration pass 1 — paused before the remap (surface blocker)

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-registration`
@ `8e37b86d` (no geometry edited in this pass). **Status:** PAUSED, findings only.

The visual-review addendum 3 (Vicky, normalized 3D) proved the accepted pass-19
vulva is placed/compressed wrongly in Y and Z. This pass began the
re-registration, found that a pure layer move cannot reach the confirmed depth
targets because the MHR crotch body does not have the reference surface there,
and was stopped so `codex/genny-crotch-resurfacing` (from `187e2945`) can
resurface the body first. Nothing in `crates/` was changed. This document
preserves the coordinate map and the gate findings for the redo.

## Confirmed targets, normalized to our frame

Reference Vicky H = 1772.7 mm. Ours H = `h` = 1.6634 m, `y_pubis` = 0.8418 m,
`z_pubis` = 0.0717 m, body depth bbox centre **z = 0.0230 m** (bbox
-0.1409..+0.1870). Reference lengths scale by `h / 1772.7` = 0.93835; y and z
are both scaled (this is what produced the lead's "our coords" landing box).

| landmark | reference (mm) | our absolute y,z (m) | our t = (y-y_pubis)/h |
|---|---:|---:|---:|
| glans | y 895.9, rel-z +50.5 | y 0.84066, z 0.07038 | **-0.00069** |
| urethra (est) | y 894.2, rel-z +49.2 | y 0.83908, z 0.06917 | -0.00164 |
| introitus centre | y 893.8, rel-z +48.9 | y 0.83874, z 0.06889 | **-0.00184** |
| introitus top / bottom | y 897.8 / 889.9 | y 0.84245 / 0.83501 | +0.00039 / -0.00409 |
| fourchette | y 891.2, rel-z +44.5 | y 0.83622, z 0.06476 | **-0.00335** |
| perineal body | y ~901.2, rel-z +6.8 | y 0.84563, z 0.02938 | +0.00230 |
| anus core mean | y 911.1, rel-z -30.9 | y 0.85485, z -0.00599 | +0.00783 |
| clit group span | y 889.9..914.5 | 0.8350..0.8581 | -0.00409..+0.00987 |
| anus core span | y 896.9..927.4 | 0.8416..0.8702 | -0.00013..+0.01709 |

Current (pass 19, same frame): glans y 0.8235 z 0.0686 (t -0.0108); urethra
0.8157 / 0.0599 (t -0.0158); introitus 0.8079 / 0.0540 (t -0.0205); fourchette
0.7958 / 0.0409 (t -0.0292, clipped by the grid bottom at -0.028); perineal
body 0.7731 / 0.0314; anus anchor 0.7503 / 0.0218 (t -0.055).

So the required anchors for a Y map are `-0.0108 -> -0.0007`,
`-0.0205 -> -0.0019`, `-0.0292 -> -0.0034`: glans→introitus 1.15‰,
introitus→fourchette 1.5‰, glans→fourchette 2.6‰ (the old spans were 9.7‰ and
8.7‰). Vertical relative moving of Z: glans +1.8 mm (0.07038 - 0.0686),
introitus +14.9 mm, fourchette +23.9 mm, plus the anus anchor to -0.006.

## Why a pure layer move cannot land

The anus agent measured the current MHR crotch: at target y 0.8362 / 0.8450 /
0.8544 the **front skin is z 0.0748 / 0.0801 / 0.0855**. The confirmed
fourchette z 0.0648 is ~10 mm *behind* the front skin; introitus z 0.0689 is
~6 mm behind it; perineal body 0.0294 is ~50 mm inside and anus -0.006 is
~79 mm inside. The accepted layer is a front height field ray-cast from that
skin (z = hit + lift), so:

- Y-only remap is possible and cheap, but leaves the compressed glans /
  introitus / fourchette floating behind the skin unless the crotch is
  resurfaced to bring the anterior skin back to reference depth.
- Any +Z "lift" as a front height field would need to pull the surface *back
  through* the body for the introitus/fourchette, which is not a lift at all.
  The perineum from fourchette to anus is an under-surface wrapping back and
  up (~78 mm long, 20 mm rise) that the current body does not have. That is
  the crotch-resurface / anus-perineum lane, not a vulva scalar change.

## Geometry conflict to resolve in the redo (do not use pass-19 constants)

Mapping the shape parameter with the three anchors implies ~0.13x local
vertical compression. The pass-19 aperture ellipse is `ap_ry = 0.001995h`
(6.6 mm tall), centred on the introitus. If the shape is remapped and the
ellipse kept, the cut top is `-0.0019 + 0.001995 = +0.000095`, i.e. the glans
at `-0.0007` lies *inside* the cut and glans/lips are deleted. If instead the
final vertices are warped after the build, the real hole survives but shrinks
to ~1 mm tall.

The reference "introitus top/bottom" (897.8 / 889.9) is the `Labia_Minora_*`
vertex-group span proxy, not the physical hole. The redo must therefore
re-derive the aperture centre, `ap_ry` and the canal intro ring from the new
compressed anatomy instead of keeping pass-19 numbers. Target: hole stays a
real through-hole; centre on `FEMALE_CANAL_INTRO_OFFSET_Y/Z`; the seam must
sit on the first tet ring.

## Anatomy / tet / gate coupling that must move together

- `crates/foreplay-people/src/pelvic.rs` uses
  `foreplay_anatomy::pelvic_system::FEMALE_CANAL_INTRO_OFFSET_Y` (-0.0205) for
  `ap_cy`, and `FEMALE_CANAL_INTRO_OFFSET_Z` (-0.0105) for the canal axis.
  After the remap these two constants must be set from the normalized anchor
  (y offset -0.00184, z offset from z_pubis to 0.06889 => +0.00285 h), and the
  apex (currently +0.008 / -0.030) left alone so the canal axis still has
  ~53 mm length (currently 57 mm). Verify tet station rings, visible throat
  alignment and the canal-axis through-hole ray.
- `crates/foreplay-render/tests/pelvic_skin_coupling_gate.rs:128` hardcodes
  `y_int = y0 / n - 0.0205 * h` for the introitus band. Replace with the
  shared constant so the coupling gate measures the moved aperture.
- `crates/foreplay-people/tests/people.rs` `row_of(-0.0158)` (meatus dip) and
  `single_mound_depth_profile_matches_reference` (`y = yp - 0.0108*h + zmm`)
  are written against the old parameter -> physical mapping. If the remap is a
  shape-parameter map these rows remain valid in parameter space; if vertices
  are warped, the probe rows must use the new map.

## Gate findings at base (unchanged here)

**Superseded:** `codex/genny-master-merge` @ `187e2945` already carries the
gate-audit rebaseline (10 active mesh gates pass; the stale pass-12 tests are
retired). The failing tests below are historical base-`8e37b86d` evidence for
this paused branch only and must not be re-fixed on top of the integrated tip.

`cargo test -p foreplay-people --test people` at `8e37b86d`: 25 passed, 1
failed — `pelvic_state_controls_are_bounded_and_keep_the_geometry_clean`
asserts the pass-12 neutral boundary count 618 for the open state, but pass 19
makes the cut state-driven (open boundary 670). Replace the stale equality with
the pass-19 state response (it is already gated by
`introitus_state_scales_real_aperture_and_throat_contracts`).

`cargo test -p foreplay-people --test vulva_mesh_measure`: 5 passed, 3 failed,
10 ignored. All three failures are stale pass-12 constants, not new geometry
breakage:

| test | measured today | stale assertion |
|---|---:|---|
| `built_mesh_minora_ridge_is_measured_independently_of_majora` | span 5 rows, 1.45‰ (2.41 mm), prominence 0.30‰ | span > 3‰ (pass-12 lobes; pass 18 thin lips) |
| `built_mesh_clitoral_relief_envelope_is_measured_on_the_render_mesh` | 2.15 x 11.2‰, aspect 5.23, 69.7 mm2 | width > 2.5‰ (pass-17 removed the hood/glans plug) |
| `built_mesh_introitus_is_a_real_open_tube_aligned_to_the_canal` | throat ring extents do not equal the raw station-1 ring | pass 19 contracts station-1 to 0.649x the cut by design |

They should be replaced by measured targets (minora: pass-18 thin-lip
dimensions; clitoral: the pass-17/18 single-mound depth gate already covers
relief; throat: assert the contracted station-1 seam matches the pass-19 cut
ratio), not silently loosened.

## Redo plan once the crotch surface exists

1. Add a monotone C1 map `y = y_pubis + F(t) h` over the grid (and aperture
   centre) through the three anchors above; keep x widths from pass 18; keep
   the mound top above the glans (identity-ish above glans so the 16 mm mound
   maps to the reference clit-group top +0.0099). Add a Z offset `dz(t)` (or
   refit each row's ray hit) so the built landmarks reach the normalized z
   column: glans 0.07038, introitus 0.06889, fourchette 0.06476.
2. Re-derive `ap_ry` and the canal intro offsets from the new centre; re-bind
   every vertex with `bind_at` / re-cast after the move.
3. Add `vulva_landmark_vertical_and_depth_alignment` gate asserting the
   normalized landmarks within tolerance (suggested ±0.0006 h in y and ±0.5 mm
   in z after the crotch resurface) and documenting the measured table.
4. Render neutral/open closeups (`pelvic_study`) and record before/after.
