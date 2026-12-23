# Anal tet anchor pass 5 — canal intro moved to the corrected external anus

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-tet-anchor`.
**Status:** tet anchor move + canal/sleeve/quadrant re-aim done. The canal
intro ring is the corrected external anus (`anal_intro_center`, same point as
`PerineumBed::anus_center`); all active gates green. The perineum funnel
surface is still topologically **closed** (a 5 mm dimple, now inside the canal
bore) — opening it into a rendered lumen is the remaining step.

## 1. What changed (`crates/foreplay-anatomy/src/pelvic_system.rs`)

* `an0` (both sexes) = `anal_intro_center(h, y0, z0)` (was
  `[0, y0 − 0.055 h, z0 − 0.030 h]`). For seed-12 / h 1.66343:
  old `(0, 0.750294, 0.021774)` → new `(0, 0.854425, −0.006000)`
  (Δy +104.13 mm, Δz −27.77 mm, the corrected arc anus).
* New public `anal_canal_deep(h, y_pubis, z_pubis)` = `an0 + (0, 0.035 h,
  0.020 h)` — `an1` re-aimed from the corrected anus along the same
  inward/up canal axis the legacy tube used (+y into the body, +z forward).
* The 4-station × 8-sector anal canal tube, its lumen skin (still 2×8 open
  rims: 32 boundary edges total with the female canal), and the
  4-quadrant `pelvic_anus_quadrant_*` pull sleeve (starts at 30 % of the
  axis, ring still 0.0115 h inner radius) all follow the same two anchors.
  Tet/vertex/group counts and radii are unchanged.

## 2. New gate (foreplay-people `perineum_anus_gate`, now 7 tests)

`perineum_funnel_is_aligned_to_the_tet_anal_canal`:
* `PerineumBed::anus_center == anal_intro_center` (< 1e-6 m).
* the 8 nearest tets of `pelvic_anal_canal_wall` to the anus are the intro
  inner ring: centroid **0.164 mm** from the external anus (the small residual
  is the pre-existing anatomy-vs-person stature scale gap ~1.2 %), radius
  0.0065 h within 5 %.
* deep ring centroid **0.174 mm** from `anal_canal_deep`, radius 0.0075 h
  within 5 %; axis points inward/up and length = |(0.035 h, 0.020 h)|.
* all four quadrant groups: nearest vertex = 0.0115 h from the corrected anus
  (sleeve starts there).
* the funnel pore floor (deepest midline vertex within 1.4 mm of the anus
  axis) lies **inside** the canal intro lumen: axial 3.98 mm along the canal
  axis (>0, < full 67.1 mm length) and radial 3.78 mm < 0.0065 h = 10.81 mm.
  So the funnel is no longer a pit in unrelated tissue — it sits in the open
  bore.

## 3. Legacy gate re-anchored

`vulva_mesh_measure::built_mesh_has_no_external_anus_or_perineum_feature` was
anchored to the *displaced* `pelvic_anal_canal_wall` centroid and tested layer
vertices in XY only. After the move that centroid sits up inside the anterior
pelvis and the XY disc counted 1609 front-layer vertices (inflated, not
leaking). It now checks 3D distance to `anal_intro_center`:
* nearest vulva-layer vertex **66.25 mm** away, 0 vertices within 6.5 mm;
* layer bottom t = −0.00433 h (y 0.83458), 19.8 mm below the corrected anus
  (asserted > 15 mm). Layer still stops at the fourchette, never reaches the
  perineum; the perineum bed owns the external anus.

## 4. Gates (release, this HEAD)

| suite | result |
|---|---|
| `foreplay-anatomy --test pelvic_system` | 4 passed |
| `perineum_anus_gate` | **7 passed** (new alignment gate) |
| `people` | 30 passed |
| `vulva_mesh_measure` | **17 passed, 5 ignored** |
| `pelvic_pose_coupling_gate` | 2 passed |
| `vulva_layer_occlusion_gate` | 3 passed |
| `skin_bed_seam_gate` | 1 passed |

(perineum rest seam crossings, self-intersections, manifoldness, pore depth
and pucker gates all still pass; perineum geometry was not edited.)

## 5. Still open (honest)

1. **Funnel is still a closed surface**: the perineum bed is a height field;
   the 5 mm pore floor still caps the dimple (no triangles were cut, no
   perineum↔lumen-skin stitch was added). No `Person::mesh` leak was created
   (perineum geometry unchanged), but visually the canal is still not open —
   the next step is a real aperture in the pore floor tied to the tet canal
   lumen ring, with a leak gate and a pore-floor gate value update.
2. No fresh render this pass (timebox); visual acceptance not claimed.
3. Small (0.16 mm) scale residual between `with_pelvic_system` anchors
   (asset stature 1.6433 m scale) and `Person` `rest_height()` (1.66343 m);
   pre-existing, now measured by the new gate.
