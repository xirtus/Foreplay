# Vulva surface pass 12 — independent built-mesh clit gate, top-band softening

**Mode:** ENGINE R&D, procedural only. Base `c1955a54` (pass 11, merged).

## Top-band change

Pass-11's elliptical hood matched the measured envelope but the upper arc
read as two raised "wings". I lowered only the top half of the hood:
`top_soft = 1 − 0.50·smoothstep(0,1,(gt/CLIT_HOOD_RY_H).max(0))`, multiplied
into `f += 0.00185·hood_var·harc·hang·pleat`. Envelope support (rx/ry/band)
unchanged: constant-target gate still reads 6.8 × 13.66‰.

Visual outcome: the top band is softer in relief, but **the winged silhouette
is only modestly reduced** — the wings are mostly the ellipse support extent,
not amplitude. Not fully fixed; reported honestly.

## Independent built-mesh gate (new)

`clitoral_relief_envelope_is_measured_from_the_built_mesh`:

- takes the actual 121×161 height-field mesh positions (no dimensional
  constants in the measurement);
- subtracts an 11×11 box mean of z (removes the broad mons/majora baseline);
- seeds at the maximum residual in the clitoral window (|x|<0.007h,
  |y−(pubis−0.0108h)|<0.012h);
- floods the 4-connected `residual > 0.00024·h` component and measures its
  bounding box.

Result after top softening: **0.0032 × 0.0127 h (5.36 × 21.10 mm)**, aspect
**4.0**. Gate: width 0.0025–0.0065 h, height 0.010–0.016 h, aspect > 2.0.
This is the high-relief core (the softer top band drops out of the threshold
component), so it is narrower than the full support envelope — it is an
independent sanity measure of tall/narrow relief, not a replacement for the
envelope-target gate. The constant-based envelope gate from pass 11 stays.

`check minora 5.6‰ actual`: the pass-11 constant gate still measures
2×LABIA_MINORA_HALF_SPAN_H = 0.0056 h; I did not add a second independent
built-mesh minora measurement this pass (no suitable separate relief
component — minora merge with majora in the residual map).

## Gates after

- people **25/25** (new independent gate included).
- `pelvic_skin_coupling_gate`: rim/skin band **0.8641** (<0.95).
- `pelvic_opening_gate` unchanged 5/5 (tet untouched).
- Through-hole/boundary/h-scaled first-ring gate passes.

Renders: `docs/people/figures/vulva/p12-*.png`. Undercut/anus still paused.
