# Vulva pass 19 — state-driven real aperture + contracted, darker throat
Base `3f981398`. Code changes in pelvic.rs + people.rs.

- **State now drives the actual cut** via `state_stretch = 1 + 0.90·open.max(spread)`
  on `ap_rx/ap_ry`, and both throat rings scale by state. Measured:
  neutral boundary 618, ap_tri 3, throat-loop bbox 11.30×6.39 mm;
  open=1/spread=1 boundary **670**, ap_tri **8**, bbox **21.48×12.13 mm**
  → area proxy ratio **3.61×** (≥2 required). New gate
  `introitus_state_scales_real_aperture_and_throat_contracts` locks this.
- **Throat**: station-1 ring radially contracted to 1.08× cut (was 1.66×;
  old 17.4mm disc gone), tint start .55→.40, ring 2 ×.80 (was .85). Throat
  remains scaled by state. No cap vertices (open boundary).
- Neutral aperture size unchanged (neutral stretch = 1), so existing
  introitus gates stay green (`vulva_introitus_is_a_real_cut` passes).

Not yet: collar petal/jagged smoothing (unchanged geometry); neutral
aperture still 6.3×4.0‰ (not ≤1.5mm closed slit); opener renders not made;
BVH shell not touched; gate-audit baseline not rerun.
