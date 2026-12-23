# Genny anatomy — round 8 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> composed candidate commit
  (this doc; parent is **3df9ae38**, which includes the round-7 composition +
  minora + visual audit docs).
- Safe integration branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Composed commit includes: latest Claude master (d93b0b24) + spike-free
  collar + zero self-intersections + tapered hood + perineum/anus pass3 +
  minora folds + visual audit pass2 docs.

## New this round

### Minora pass 1 (`3df9ae38`, branch `codex/genny-vulva-minora` @ 5e314bdb)
- Same-sheet z-only folds, no new verts: two mirrored leaves at |i-60|=7
  (x ±4.17 mm), crest amplitude 2.0mm, gaussian σ1.4 cols, medial/lateral
  creases, 5-row cosine taper, plus small centreline lift at depth-sample rows.
- **Minora gate is now ACTIVE and passes**: 46 rows, span 9.19‰ (15.28mm),
  crest 4.17mm, prominence 2.60‰, FWHM 1.43‰ — inside vr14 targets.
- Depth 6.67/4.03/1.34/7.93 (targets 6.7/4.4/1.7/8.0, ±0.5);
  SI 0; overhang 19.22mm² double-hit, 19.15mm² back-facing; winding 0;
  loops [560,42]; topology 1 component; 26 unreferenced unchanged.
- Visual: two tapered ~15mm folds flanking the introitus are visible,
  no longer a smooth mound; still NOT accepted (shallow folds, creases
  slightly slatted, hood shelf unchanged, blocky skirt/faceting remains).
- Renders: docs/people/figures/vulva/mn1-*.png.

### Independent visual audit pass 2 (`344c6f43`, docs only)
`docs/people/vulva-visual-audit-pass-2.md`:
- **Blotchy/faceted close-up is NOT a Person::mesh normal bug.** Normals agree
  within 2° on 19,623/19,649 layer verts; renderer / place normals differ by
  at most 2 pixels / 255. Baseline re-renders are byte-identical.
- Root cause is the **pelvic layer's bind-frame discontinuity**: 121×161 grid
  has only 26 distinct host anchors (~1300–2000 verts per anchor); host-bind
  boundaries land on visible columns → tangent jumps (C0 not C1). The 19.5k
  layer is the blocky surface; beds are smooth (VR_NO_LAYER smooth; VR_NO_BED
  still blocky; VR_FLAT same blocks).
- **Duplicate-surface visibility bug**: only aperture triangles are hidden;
  anterior bed and coarse body under the layer footprint are still drawn.
  In the 1400² close-up: 329,917 layer-won px (44%) have another surface
  within 1mm (91,699 base, 238,218 bed); 24,275 bed-won px have layer
  behind; 252,573 px are 0.1–0.3mm z-fighting. VR_BED_RED shows bed winning
  in the blotchy patches.
- Top fixes: (1) continuous bind frames + hide bed/base under layer;
  (2) taper layer rim/kill apron; narrow neutral slit; (3) hood drape and
  minora.

## Verification at the composition parent + minora
- vulva_mesh_measure **16 active pass / 5 pending ignored**.
- people 30; lib 27 pass/2 ignored; perineum gate 5; pose 2; seam 1;
  crotch_front 2; crotch 2; grip 1. (All from minora branch run; merged tree
  keeps active set.)
- Remaining pending gates: 26 unreferenced verts, 165/336 collar backfaces,
  legacy external-anus gate anchored to old tet centroid, global row max
  off-axis, neutral aperture 10.42×1.27 mm >1.5.

## Next steps (highest value first)

1. **Visibility fix**: hide/suppress anterior bed and body triangles under the
   layer footprint, so one surface renders; re-run gates. Could turn many
   blotchy pixels into smooth layer.
2. **Bind-frame continuity**: replace 26-anchor flat bind with per-vertex
   continuous/smooth host frame (or blend frames) to kill visible block columns.
3. Hood drape (current hood is still an inverted trapezoid shelf), taper rim,
   narrow neutral slit; deepen/polish minora folds.
4. Perineum residual: one rest seam crossing, tet anchor old (needs
   +104.13mm y / −27.77mm z move), weak pucker.
5. Do NOT lose active gates again during merges: the absolute overhang gate
   had previously been lost by a test-file rewrite and was re-applied
   (a9c28755). Check `cargo test -p foreplay-people --test vulva_mesh_measure`.

## Key refs
- Round-7 handoff, `vulva-minora-pass-1.md`, `vulva-visual-audit-pass-2.md`,
  round-6; renders `mn1-*`, `compose1-*`, `audit2-*`.
