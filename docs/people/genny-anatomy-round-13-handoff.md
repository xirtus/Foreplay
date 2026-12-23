# Genny anatomy — round 13 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit
  (parent **ce3b61d4**): composed candidate + rim-taper core fix + closed
  neutral slit + pending-topology gate activations + composed render set 5.
- Safe branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Active gates at ce3b61d4: lib 27/2 ignored, people 30, vulva_mesh_measure
  **21 pass / 1 pending ignored**, occlusion 3, perineum 8, pose 2,
  skin_bed_seam 1, crotch 4.

## New in this round

### Rim taper (`bda8c132`)
Root cause of rim rectangle: row-only vulva_z_shift applied full width via a
20-col feather, plus labia majora support env=(1−tv²)^.80 × latp=(1−lv²)^1.15
(a literal rectangle with infinite slope at |tv|=1, hard top edge).
Kept fix: shift_w = smoothstep(0,4,j)·(1−smoothstep(.0025,.008,ax)),
env/latp multiplied by (1−smoothstep(.75,1,|v|)).
Measured closeup: majora top-edge luminance step +8.0→−1.6; rows |dL/dy|>15:
807→243; lower-band p99 27.04→14.10; global p99 7.37→3.70.
Residual central anchor cliff 93/255 and faint rectangular outline; partial.
Do not use narrow shift_w unchanged — see row-max fix.

### Neutral aperture closed slit (`9c146400`)
Neutral RX .00315h → .00044h (RY .00037h); old wide ellipse kept as open
endpoint (.005985/.000703h); linear state factor replaced by eased
s²(3−2s); aperture_ellipse/throat scale follow live rx.
**Neutral seam 1.48×1.23mm** (gate ≤1.5 PASS; was 10.42×1.27); open seam
20.20×2.41mm, bbox area ratio 26.3×, loop 10→82, throat ring 21.48×2.52mm,
width ratio 1.079; straight-back ray open; depth/midline/symmetry/SI pass.
Gate `neutral_aperture_is_a_closed_slit` now active. People loop counts
updated structurally (42→10 at neutral etc). Only 3 configs measured; tall
vertical-slit shape not achieved (1.48×1.23 nearly round) and no independent
render review.
### Row-max interaction fix (`f3439281`)
After composing rim-taper with the newly active clit-window row-max gate,
6/7 rows failed. Neutral slit was NOT the cause (revert gave identical 6/7).
The rim-taper's shift_w core (smoothstep .0025–.008 of |x|) left the ±7mm
shoulder above the calibrated midline. Fix: widen flat core to
`1−smoothstep(.007,.012,ax)` → row maxima return to exact pre-taper 0/7 fail;
all central (+1.6..2.3mm over shoulder). Caveat: wing lift reduced at
4.2–11.6mm, not re-rendered independently; after this fix compose5 is the
current render.

### Pending-topology gate corrections (`6de2e33a`)
- collar backface gate retired as impossible: 165/336 throat triangles are
  the inner funnel wall; instead active gate verifies **0 front-visible**
  backfaces (hidden inside rolled rim) via 4 sample points/tri.
- global row max gate restricted to clit window |x|≤0.007h; now active, 0/7
  fail after row-max core fix.
- external anus gate unignored/renamed active: 1,416 anus/perineum verts.
- unreferenced-vertex compaction tried (20465→20439, grid_map exported, vulva
  21 pass) but REVERTED: people landmark tests lost removed row-11 centre
  vertex (interp introitus z −.68mm) and wrapped pose stretch 1.0045→1.2438.
  Experiment kept at 8802a6c4; pending 26 unreferenced remains.
- Suite after composition: **21 pass / 1 pending ignored** (only 26 unreferenced).
- docs vulva-gate-audit-19.md.

### Open anus, full-bed, smooth hood leaf from round 10 remain in candidate
(see round-12 handoff): perineum gates 8, top-sheet zigzag gone, hood dome.

## Fresh renders
`docs/people/figures/vulva/compose5-*.png` (21 captures from current tree).

## Still open
- Visual acceptance: rectangle outline, central anchor cliff, folded/plate
  relief may remain; 1.48×1.23 slit not a tall slit; inspect compose5.
- Only pending gate: 26 unreferenced vertices.
- Pre-existing nondeterministic perineum alignment gate (observed flake).
- No fresh independent visual review / no acceptance sign-off.

## Next
1. Examine compose5; decide if visual acceptance now plausible.
2. Tall vertical slit shape (not near-round), if desired.
3. Retry unref compaction maybe via exported grid map + preserving row-11
   centre vertex or adjusting landmark gate to interpolate removed vertex.
4. Queue from user: Genny Sync & DeepSeek Coordination — sync foreplay-anatomy,
   motion, people, skin, physiology (pelvis plugin hooks) into xirtus/genny,
   verify tests, push/merge main, open DeepSeek Handoff issue on xirtus/genny.
