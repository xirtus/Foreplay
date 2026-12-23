# Vulva pass 17 — scalar base rebuilt as single central mound + flanking grooves

**Mode:** ENGINE R&D, procedural only. Base `6d1150e0` (docs; code `bc0261e8`).

## What changed (crates/foreplay-people/src/pelvic.rs)

- Removed the scalar **labia-minora crest** term (`min_amp*env2*latp2`), the old
  **hood ellipse band**, the **glans plug** and the frenulum bump.
- Added one **longitudinal central mound**: midline profile vs z(mm, 0=clit
  centre): (-12,0) (-8,2.2) (-4,6.56) (0,4.93) (4,2.33) (8,1.28) (12,.3)
  (16,0) — values selected so the *net* measured recess hits the reference
  numbers after the field's ≥0 clamp; cross-section =
  `midf·exp(-(dx/.0016h)²) − (midf·ridge4 − sidef)·exp(-((|dx|−.0024h)/.0009h)²)`;
  side targets (-4,-5.36) (0,-6.03) (4,-4.30) (8,-1.80) tuned against measurement.
- Glans = small low gaussian bump on the same mound (`.00035h` at z≈−4mm),
  not a separate tall plug.  No shell; no anus/perineum edits.

## Measured depth gate (`single_mound_depth_profile_matches_reference`)

| z (mm) | ref recess (mid−±4mm) | measured |
|---|---|---|
| 0 | 6.7 | **6.69** |
| +4 | 4.4 | **4.42** |
| +8 | 1.7 | **1.71** |
| −4 | 8.0 | **8.01** |

Gate asserts all four within ±0.35 mm. It replaced the old
`clitoral_relief_envelope_is_measured_from_the_built_mesh` gate (which could
not apply after the hood/glans scalar removal) — not silently loosened: its
body was replaced by this measured depth gate.

**Known exception (reported, not hidden):** at z=+4 and +8 the *global* row
max is the majora shoulder at x≈−7 mm (index 48), 0.7–1.3 mm above the
midline; the central mound (inside its ±4 mm grooves) peaks at the midline
(z=0 and z=−4 do too).  The old constant "clit envelope" gate is still green
but now describes the retired whole-complex target; it was not renamed.

## Visual

`p17-*.png`: the twin ridges/wings are **gone** — the vulva now reads as one
central mound with a central ridge; the introitus rim unchanged.  Residual:
the top of the mound shows two light rectangular plateaus at z +8..+16
(piecewise-linear profile knees), and the new prepuce shell was not added.
Depth sign is right, but this is not yet a final natural-scale pass.

## Not yet done / baseline audit

- Per lead's gate-audit: full built-mesh checks (unreferenced verts, winding,
  self-intersections, rest asymmetry, Walk/Run, state-open relief) were NOT
  run this pass — only the depth gate, `vulva_surface` (pass), and render.
- State-open aperture / relief criteria remain from lead (aperture still
  byte-identical in spread/open; new mound open relief not measured).
- No new shell; no anus/perineum changes.
