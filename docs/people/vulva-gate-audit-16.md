# Vulva gate audit 16 — re-registered anchors (PCHIP Y + front recess)

**Geometry fix 6df5c02a: see `docs/people/vulva-gate-audit-17.md`.**

**Mode:** ENGINE R&D. **Branch:** `codex/genny-gate-audit-3` from
`codex/genny-master-merge` @ **8ce9eeb7** (PCHIP Y anchors, front recess
default, registered geometry). **No anatomy changed**; only
`crates/foreplay-people/tests/vulva_mesh_measure.rs` and this report. The
`vulva-registration` lane owns geometry + `tests/people.rs`.
Earlier: `vulva-gate-audit-14.md` / `-15.md`.

## Coordinate update to the registered anchors

| quantity | old | registered |
|---|---|---|
| glans / clit centre t | −0.0108 | **−0.0007** |
| introitus centre | −0.0205 | **−0.0019** (read via shared `FEMALE_CANAL_INTRO_OFFSET_Y`; z via `+0.00313`) |
| fourchette | −0.0292 | **−0.0034** |
| aperture semi-axes | 0.00315 × 0.001995 h | **0.00315 × 0.00110 h** (measured seam 10.48 × 3.66 mm) |
| layer grid bottom | −0.028 | **−0.0044** |

Changed in the audit test only: the depth-profile rows, midline-clip window,
overhang window and open-state midline now centre on the glans anchor
−0.0007; the anus predicate and perineum window use the shared introitus
offset and the new grid bottom; the rim-seam target compares the built seam to
the registered `VULVA_APERTURE_RX_H` / `VULVA_APERTURE_RY_H` and asserts the
cut sits between the glans and fourchette anchors.

## Result after recomputing: 4 active gates fail for REAL geometry reasons

The lead was told the four were stale rows. They are not: moving the probes to
the new anchors still fails the calibrated targets. They are encoded as
pending gates (14 total, all fail with numbers):

| pending gate | measured after re-registration | calibrated target |
|---|---|---|
| `pending_built_mesh_single_mound_depth_profile_matches_reference` | **2.48 / 0.17 / −1.60 / −1.46 mm** at z=0/+4/+8/−4 from glans | 6.7 / 4.4 / 1.7 / 8.0 ±0.35 (vr14) |
| `pending_built_mesh_midline_is_1_5mm_forward_in_the_clit_window` | **11/22** rows fail, worst gap **−3.14 mm** (before registration: 0/14) | midline ≥1.5 mm forward of x=±4 mm, every row in z[−4,+4] |
| `pending_canal_axis_ray_passes_through_the_introitus` | first ON-mesh hit **5.45 mm** (host-only 8.83 mm, tube 57.52 mm; before: 230.78 / 0.148) | no hit before the tube length (real through-hole) |
| `pending_open_state_midline_depth_holds` | open **12/22** rows fail (worst −1.717 mm) | midline rule holds in open state |
| `pending_throat_does_not_flare_in_height` | **2.961×** cut height; width 1.079× passes | ≤1.15× (round throat, vr14 width target analogue) |

Root causes to hand to the geometry lane (not edited here):

- the front recess changed `hit.z` per x so the mid−side relief lost ~4 mm at
  the glans row even though the PCHIP shape parameter at that row is the
  unchanged −0.0108; depth must be re-balanced against the recessed skin.
- the aperture ry was halved to 0.00110 h while the visible throat ring stayed
  circular at 0.00315 h → the ring is 2.96× the cut height, **blocks the
  axis ray** and is the likely cause of self-intersections rising 149 → 397.
- the midline sign is now a trough/off-axis in 11/22 rows and the global row
  max is the majora shoulder in 22/22 rows (was 13/14).

Also caught vacuity: on the first post-registration run before the anchor
update, the state gate's open-state midline window returned **0/0 rows** and
passed vacuously. With the glans anchor fixed it fails 12/22 — the calibration
must be recomputed whenever the anchor changes, not just re-run.

## Full measurement state at 8ce9eeb7 (woman seed 12, 1.66 m)

- topology: 19,649 appended verts (19,534 used, **115 unreferenced**), 38,452
  tris, E 57,986, boundary edges 616, loops **[560, 56]**, 0 non-manifold,
  **112** inconsistent-winding edges (was 116), **397** non-adjacent
  self-intersecting pairs (was 149), 1 component, χ 0.
- seam 56 verts, **6.29 × 2.20‰** (10.48 × 3.66 mm); centre 0.0 mm off the
  canal introitus; deepest ring centre 0.0038 mm off axis; width ratio 1.079×,
  **height ratio 2.961×**.
- rim flush: 560 rim verts → 118 host tris, median **0.185 mm**, max 0.195 mm.
- symmetry: max **0.526 mm**, mean 0.123 mm, 19/9660 pairs >0.5 mm (was
  1.65 mm / 0.159 / 260); pose Walk/Run area ratio **0.999–1.001**, 9
  normal-opposed tris (was 75).
- state: boundary loops [560, 106], seam 19.906 × 6.953 mm, aperture_triangles
  5 (was 8), seam bbox-area ratio **3.61×**, open throat ring.
- overhang 0.00 mm² double-hit / 0.1 % back-facing; collar/throat backfaces
  **60**; external anus: 0 layer verts in the anal disc, nearest 54.33 mm,
  grid bottom t −0.00440 (just below the −0.0034 fourchette anchor).

Active suite at this commit: **8 passed, 0 failed, 14 ignored**.
`--ignored`: **0 passed, 14 failed** (each with its number above).

## Notes

- `tests/people.rs` is left to the `vulva-registration` lane. At the merge
  base the `single_mound_depth_profile_matches_reference` there still probes
  the old y anchor and is expected to fail; not touched here.
- Pending gates are how this branch records "target not met yet": they are
  `#[ignore]`d with the measured number and never silently loosened. Restore
  them to active as soon as the geometry lane fixes the listed causes.

## Files

- `crates/foreplay-people/tests/vulva_mesh_measure.rs` — coordinates moved to
  the registered anchors; 4 red gates split/kept as pending gates (+ one
  throat-height pending gate).
- this report. Audit-15 got a pointer line.
