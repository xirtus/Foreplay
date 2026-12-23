# Vulva surface pass 11 — clitoral complex to measured tall/narrow envelope; minora closer to ref

**Mode:** ENGINE R&D, procedural only. Base `f23cb43b` (pass 10, merged).

## Changes (crates/foreplay-people/src/pelvic.rs)

Reference from pass 10 (Vicky/Mandy, per-mille H): clitoral complex
**6.5 × 13.9**, labia minora side 4.5 × 4.6.

- **Elliptical clitoral hood** (was a round R = 4.4‰ circle):
  `hr = sqrt((dx/0.0027)² + (gt/0.0083)²)`; band `(hr−1)/0.26` in the
  normalized ellipse (same relative band width); hang angle now uses the
  normalized ellipse angle; pleat angle likewise.  New public constants:
  `CLIT_HOOD_RX_H=0.0027`, `CLIT_HOOD_RY_H=0.0083`,
  `CLIT_HOOD_BAND_REL=0.26`.
- **Glans tall/narrow**: 0.00185 × 0.00245 h → **0.00145 × 0.0032 h**
  (`CLIT_GLANS_RX_H`, `CLIT_GLANS_RY_H`).
- Resulting measured envelope: width **6.8‰**, height **13.66‰**
  (vs ref 6.5 × 13.9) → aspect h/w 2.0 (ref ~2.14), previously 1.0 round.
- **Labia minora further shortened**: `tv2` half span 0.0048 →
  **0.0028 h** ⇒ span 9.6→**5.6‰** (target 4.5; chosen 5–6 range to avoid
  overcorrecting).  Width base constant exposed as
  `LABIA_MINORA_HALF_W_H=0.0020` (unchanged); majora constants
  `LABIA_MAJORA_CENTRE_H=0.0090`, `LABIA_MAJORA_HALF_W_H=0.0078` exposed.

## New gates (foreplay-people/tests/people.rs)

`clitoral_complex_and_labia_envelopes_match_the_measured_reference`:
- clitoral envelope width 0.0065 ± 0.0008 h, height 0.0139 ± 0.0008 h,
  and aspect > 1.8 (tall/narrow).  (Computed from the published dimensional
  constants that feed the height field.)
- minora vertical span between 0.004 and 0.0065 h (ours 0.0056); width
  0.003–0.0055 h (ours 0.0040).
- majora side width 0.014–0.021 h (ours 0.0156); inner gap < 0.004 h
  (ours 0.0024).

`vulva_surface_has_meatus_and_reading_labia` sample row moved −0.017→−0.014 h
(the shortened minora no longer reach −0.017); it still asserts the outer
majora peak lies lateral to the inner minora.

## Gates after

- `foreplay-people`: **24/24** pass.
- `pelvic_skin_coupling_gate`: rim/skin band **0.8641** (<0.95), full band
  0.9570 reported separately.
- `pelvic_opening_gate`: unchanged (tet untouched) 5/5.
- Through-hole / boundary / h-scaled first-ring alignment gate passes.

## Honest notes

- The tall elliptical hood is a strong shape change; in the close-up it now
  reads as two tall arching folds flanking a vertically stretched glans.
  It matches the measured envelope much better, but at extreme zoom the top
  band looks somewhat "winged"; no undercut attempted.
- The envelope gate uses the dimensional constants (same ones feeding the
  field), not an independent mesh-measured silhouette; flagged.
- Remaining: collar facets/bright cap, undercut, anus paused; introitus
  still a 6.3×4.0‰ through-hole vs reference closed slit.

Renders: `docs/people/figures/vulva/p11-*.png`.
