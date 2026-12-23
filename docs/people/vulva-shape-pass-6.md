# Vulva surface pass 6 — neutral introitus tuned down 16 %, minora closed slightly

**Mode:** ENGINE R&D, procedural only. Base `76c22f69` (pass-5 doc commit,
code state from `00de1b13`).

## Changes

- `FEMALE_CANAL_INNER_INTRO` 0.00375 h → **0.00315 h** (−16 %) and the
  aperture ellipse the same: `ap_rx` 0.00375 h → **0.00315 h**, `ap_ry`
  0.002375 h → **0.001995 h**.  Neutral opening shrinks from ≈12.5 × 7.9 mm
  to **≈10.5 × 6.6 mm**; the rim/collar/throat are sampled from the same
  shared circle so through-hole + tet-first-ring alignment is unchanged.
- Labia minora centre `c2` base 0.0035 h → **0.0032 h** (~9 % closer to the
  midline); spread/opening scaling still applies.
- No other geometry was touched (no anus in this pass).

## Gates after the tuning

- `foreplay-people --test people`: 23/23 pass (through-hole, boundary
  components [40,40,66,560] from the pass-5 attempt are NOT present — the
  accepted topology is the pass-2/3 shape: only the vulva loops).
- `foreplay-anatomy --test pelvic_system`: 4/4 pass.
- `pelvic_skin_coupling_gate`: pass — rim/skin band (506 grid verts,
  |x|<0.004h) ratio **0.8678** (`<0.95`), full band incl. throat **0.9570**
  reported separately.
- `pelvic_opening_gate`: 5/5 pass — canal ring ratios
  `[0.8256, 0.7523, 0.7561, 0.8221, 0.9201]`.

Renders (same cameras): `docs/people/figures/vulva/p6-*.png`.

## Anus status — still not implemented

The pass-5 cleft sheet was reverted and I did not implement a new one this
pass. A quick probe of actual body vertices in an xy 12 mm radius around the
tet anal centre found only 8 vertices, spread over sectors (pairs at
±.0048/±.0051 y≈.7489 z≈.0032, ±.0066 y=.7437 z=−.0243, ±.0092 y=.7578
z=−.0272, ±.0094 y=.7556 z=.0288, ...) — the body has no dense natural ring
around the anus. So the "real lateral wall-hit strips joined at raphe" still
needs a dedicated pass; do not mistake this tuning commit for anus work.
Undercuts and throat smoothing are also still open.
