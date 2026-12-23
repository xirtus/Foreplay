# Genny anatomy — round 12 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit
  (parent **0be8c88a**): composed candidate + top-bed extension + open anus
  lumen + smooth asymmetric dome hood leaf + compose4 renders.
- Safe branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.

## New in this round

### Dense bed reaches the whole sheet (`efe9da36`)
- SkinBed `in_set` bounds |x|<0.036h,t<0.028 -> |x|<0.050h,t<0.040.
  Dense patch reaches t=0.0335 (was 0.0226), |x|=0.0493h, covering the layer
  grid (t≤0.030, |x|≤.0215h). 1897→3345 verts, 3584→6400 tris, hidden host
  56→100, TPS samples 42→69, residual 0.0. No other production changes.
- **Top-sheet zigzag GONE**: rows 340-460 luminance jump max 2.00→1.19, mean
  1.15→1.00, rows jump>1.2: 37→0. Pixel diff 94,046/1.96M.
- All gates green; noted a pre-existing nondeterminism of
  perineum_funnel_is_aligned_to_the_tet_anal_canal (5.029mm ring offset
  reproduced on baseline 33f1e119): flaky independent of this change.
- Lower rolled-rim band unchanged (tried 2 blends; neutral/worse).

### Anal funnel opened into the moved tet lumen (`13d6857b`)
- `anal_canal_mouth(h,y,z)=anal_intro_center+(0,.0050,0)`; new
  ANAL_CANAL_INTRO_RADIUS=.00065h (1.081mm @1.663m), mouth depth 5mm. The
  4-station x 8-sector anal tube now runs mouth (5mm down at pore floor) →
  unchanged anal_canal_deep, horizontal rings for this tube.
- perineum_bed `cut_anus_aperture`: removes 30 pore-floor tris (single 22-edge
  hole loop), adds 8 rim verts + 22-vertex mid ring, two-stage collar (radial
  quad strip + sector fan), drops orphans. 14993→15010 verts; 29184→29212
  tris. Pucker/raphe/window unchanged.
- `vulva_review` appends tet canal lumen skin (last 32 verts/48 tris, dark
  rose) and snaps its 8 mouth verts to bed ring for rendering.
- **Perineum gates now 8 pass**, incl new no-leak gate
  `perineum_anus_aperture_is_watertight_and_passes_axis_rays`: boundary is outer
  800 + tet deep rim 8 only; 4 axis rays reach tet end (62.8mm) unobstructed;
  radial rays hit walls; outside-ring rays all hit skin. Pore 2.16mm across,
  5mm deep.
- Visual: under/closeup now show a real dark-rose octagonal lumen opening;
  pucker preserved, no seam flap; natural-under byte-identical (too subtle at
  natural scale). docs/people/anus-open-pass-6.md, renders open1-*.
- Residual: 3 tiny up-facing collar slivers .0055/.0078/.0224mm²; pre-existing
  0.166mm stature-scale seam residual snapped in render/welded in gate.

### Hood leaf pass 7 — smooth asymmetric dome (`7854595f`)
- Removed narrow pass-6 fold fields (arch gaussian, ridge, trough, twist);
  single smooth forward BULGE 2.3mm, root 5.2mm, hem 10.8mm (≤11.62), DROP 5.3,
  SLANT .25, hem roll .35. Topology unchanged 1628 tris/816 verts, chi2,
  0 boundary, SI 0. back/front 44.62mm² each, bbox x±5.40, y839.70..845.29,
  z74.25..81.05, nearest sheet vertex .080mm; glans 840.618; hem +x .918mm
  below anchor.
- All gates green (17 mesh etc). Visual: deep folds gone, reads as soft
  asymmetric dome with one smooth slanted hem, bigger/balanced, no torn
  notch. Residual faint diagonal terrace ripples at −x edge from row-30
  z_root envelope; glans reveal reduced (no arch).
- Composition gate fix (`0be8c88a`): front=back tie 44.62 each changed by float
  summation after bed extension; allow 0.05mm² tolerance (documented).

## Verification at composed tip (before docs commit)
- lib 27 pass/2 ignored; people 30; vulva_mesh_measure **17 pass / 5 pending**;
  occlusion 3; perineum **8**; pose 2; seam 1; crotch 4.
- Fresh renders: docs/people/figures/vulva/compose4-*.png (21).

## Still open
- Visual acceptance: soften remaining folded/plate relief, tapered rim instead
  of rectangular skirt; hood dome has faint diagonal terraces; no glans reveal.
- 26 unreferenced verts; 165/336 collar backfaces; neutral aperture
  10.42×1.27mm (>1.5); global row max off-axis; lower rolled-rim ledge.
- No thorough visual check of new open anus at natural scale (subtle).
- Pre-existing flaky perineum alignment gate; pre-existing unrelated likeness
  duplicate `face =` and muscles heavy tests.
