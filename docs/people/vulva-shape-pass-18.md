# Vulva pass 18 — smooth mound, global row max restored, thin minora lips

Base `a308479e` (pass 17 code). Code commit follows this doc.

- `interp` now uses smoothstep between knots (removes piecewise-linear knees).
- Majora shoulder attenuated near clit rows via
  `(0.25 + 0.75·smoothstep(.0034,.0078, ax))` on the majora term.
- **Global midline row max check re-enabled** (was dead `let _=imax`).
- Thin minora lips restored: low gaussian at |dx|≈4.1 mm, z −15.5..−1 mm,
  half-width .00072h, amplitude .00032h (16 mm long, ~2 mm wide).  Not leaf
  shells, not hanging pads.
- z=+8 groove target retuned to −.65 because majora masking altered the side.

Measured depth gate (now asserts global imax==60):
z0 **6.60** (ref6.7) · z+4 **4.38** (4.4) · z+8 **1.73** (1.7) · z−4 **8.05** (8.0)
mm; all within ±.35; `vulva_surface` passes.

Renders p18-*.png.  View: single mound, no wings, smoother top; thin lips low.

NOT done: shell/BVH second-hit gate (≥8 mm² and ≥20% backfacing), aperture/
collar/cap jaggedness, state-open no-op, baseline gate-audit rerun.  These
remain blockers from visual review.
