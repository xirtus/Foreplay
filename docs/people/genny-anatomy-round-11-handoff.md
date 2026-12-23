# Genny anatomy — round 11 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit
  (parent **27ca1aec**): composed candidate + plate C1 fix + tet anchor move
  + asymmetric hood leaf + compose3 renders.
- Safe branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Active gates after composition: lib 27/2 ignored, people 30,
  vulva_mesh_measure **17 pass / 5 pending**, vulva_layer_occlusion **3**,
  perineum_anus **7**, pose 2, skin_bed_seam 1, crotch 4.

## New this round

### Broad-plate root cause and C1 fix (`308a0dad`, plates pass 1)
The horizontal plates were the piecewise-linear `vulva_z_shift(t_row)`
calibration table (knots 0, −1.75, +3.76, −5.52, 0 mm across five t knots)
applied x-invariantly over the whole 121-wide sheet. Slope jumps at 5 knots
made 4 straight horizontal creases. Ablations: no-AO diff .08; no-preset .39;
no-minora .26; no-hood .34; no-field still plates; **no-zshift → smooth pillow**.
Fix: lateral-wing C1 cubic through identical knot values, smoothstep per
interval, blended only for |x| 2.6–4.8 mm (full-width C1 sagged the glans
window by .5mm and caused 12 shell∩grid intersections). Glans window is
byte-identical → SI stays 0, all gates green. Crease luminance jumps
116→104, 160→150, 130→118; 53,518/1,960,000 closeup pixels changed.
Residual: top-sheet zigzag at t≈0.021 (rows beyond dense SkinBed patch fall
back to coarse host); next fix is extending dense bed over the whole grid.
Details docs/people/vulva-plates-pass-1.md + plates1/ renders.

### Tet anal anchor moved to corrected external anus (`7b206aad`)
- `pelvic_system.rs`: an0 (both sexes) = `anal_intro_center(h,y0,z0)`.
  Seed-12 old (0,.750294,.021774) → new (0,.854425,−.006000) (Δy +104.13mm,
  Δz −27.77mm). New `anal_canal_deep` = an0+(0,.035h,.020h); an1 re-aimed.
  Four-station/8-sector anal tube + 4 sleeve quadrant groups follow new anchors
  (counts/radii unchanged). with_pelvic_system validates.
- New active gate `perineum_funnel_is_aligned_to_the_tet_anal_canal` (perineum
  gates now 7): tet intro ring centred .164mm from PerineumBed anus_center;
  deep ring .174mm from anal_canal_deep; sleeve starts at anus; funnel pore
  floor inside canal lumen (axial 3.98mm of 67.1mm, radial 3.78<10.81mm).
- Re-anchored old `built_mesh_has_no_external_anus_or_perineum_feature` to 3D
  anal_intro_center: nearest vulva layer vertex 66.25mm, 0 within 6.5mm,
  layer bottom 19.8mm below anus. Still green.
- **Still closed topologically**: funnel 5mm dimple floor not cut, no lumen
  stitch; opening it is TODO. No fresh render. docs anus-tet-anchor-pass-5.md.

### Asymmetric hood leaf (`3d7cc5a7`, hood leaf pass 6)
- Hood shell reshaped from symmetric rounded cap to asymmetric fan leaf:
  root 4.0mm wide fans to 10.4mm (≤0.007h=11.62); hem slanted, +x low at
  y=839.86mm (0.758mm below glans 840.618), arch at u=−.25 lifts to ~841.8
  exposing upper glans; forward ridge (u=.35), trough (u=−.45), twist.
  Closed genus-0 pillow preserved: 1628 tris/816 verts, chi2, 0 boundary,
  2 components, SI 0 (shell×sheet 0, shell×shell 0), back 37.57mm²/front
  37.57mm²; nearest sheet vertex .092mm; bbox x±5.20, y839.86..845.29,
  z73.51..81.00.
- 17 sweep variants; 9 pass hood+SI; chosen 6. Rejected several due SI or
  front<back tie.
- Fixed two gotchas: fan-shaped anchors moved pubic landmark .004mm
  (sheared wrapped pose); reverted to pass-5 u-uniform columns -> pose 2
  pass. W_HEM 5.0 made degenerate hem sliver; 5.2 clean.
- Visual: front zoom no longer rounded U bowl — thin leaf, narrow root,
  fanned slanted rolled hem, asymmetry, underside visible. Still not final:
  wrinkled shading on raised side, likely small. Renders `hl1-*.png`.

### Fresh composed render set
`docs/people/figures/vulva/compose3-*.png` (21 captures after composition).
Still visually not accepted: asym leaf looks a bit torn/wrinkled; broad plates
reduced but not gone; large lower skirt persists; no fresh tet-open render.

## Pending gates / gaps
- 26 unreferenced verts; 165/336 collar backfaces; global row max off-axis;
  neutral aperture 10.42×1.27mm (>1.5); legacy external anus gate is now
  re-anchored and green (see above).
- Top-sheet zigzag (dense bed ends at t≈.021); lower rolled-rim/throat skirt;
  broad plates residual; no open anus lumen; no final visual acceptance.
- Pre-existing unrelated test failures: likeness duplicate `face =`; muscles
  heavy_man/woman/slim_man (muscles.rs:93).

## Next
1. Extend dense SkinBed over full grid (fix top zigzag) and taper lower rim
   skirt to kill remaining rectangular ledges.
2. Open perineum funnel to the moved tet lumen with leak gate; pucker renders.
3. Refine asymmetric leaf (remove wrinkled shading), maybe hood+minora composition.
4. 26 unrefs/backfaces/neutral slit remain.
