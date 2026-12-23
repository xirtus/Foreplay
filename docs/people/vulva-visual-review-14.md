# Vulva visual review — pass 14 matched-view snapshot audit

**Date:** 2026-12-23. **Mode:** ENGINE R&D, review only.
**Branch / base:** `codex/genny-visual-review` at `bc0261e8`.
**Accepted geometry:** pass 12 `2602736d` — `crates/foreplay-people/src/pelvic.rs`
is unchanged between `2602736d` and this base (review diff is example + docs only).
**No core anatomy was edited for this report.**

This is a visual reviewer's audit of the accepted built mesh against the six
reference bodies at matched scale and view. Only derived numbers and our own
renders are in the repo; no reference pixel, crop, mesh or byte is committed.

## Verdict

The numeric envelope gate passes and the p12 gallery is current, but **the
built surface does not read like the reference at matched scale**. Read as
shape, the accepted layer is:

- a tall closed **horseshoe of two raised bands** around the glans (residual
  row peaks ±4.8 → ±3.6 mm, 1.3–2.1 mm above the local mean over
  t = −10.8…−5‰) — the "wings";
- **two large minora lobes** below it at ±5.4 mm, 3.08 mm residual
  (t = −13‰) — the wings that survive after the hood term is removed;
- an **open 6.3 × 4.0‰ hole** with a wide, bright, flat collar and an even
  wider throat ring (17.39 × 9.84 mm = 10.46 × 5.91‰) that reads as a
  saucer/disc, not as a lumen;
- **no undercut** (the whole layer is a single-valued height field:
  0 / 1665 grid triangles face away from the front camera) and **no
  anus/perineum**.

The reference (Vicky, and Mandy to ~0.1 mm) at the same scale is a **single
central mound on the midline with recessed grooves at x ≈ ±4 mm**, soft thin
folds either side, and a closed slit; the hood is a small fold curling over a
glans with a real cavity under it (33.1 % of the Vicky "Clitoris" group's
triangles face away from the front view; 18.9 mm² of front-view double-hit
area within 6 mm depth). The inherited "clitoral envelope" 6.5 × 13.9‰ is
the **whole** complex (both grooves + mound + fold apices), not a hood, and
must not be used as a hood target.

## Matched-view set

### Reference

Inspected all 56 plates (README, framing, cameras, `framing.json`):
six subjects — **Vicky, Mandy** (authored vulva folds), **Nicole** (much
lower relief, a central protrusion with two tiny nubs), **Jason, James**
(male), **Halloween** (no genital geometry). Only the front pelvis close-up
exists in the plates: 1000 × 1000, 0.56 m vertical span (0.56 mm/px, centre
0.515 H) — the vulva is about 45 px tall, too coarse for hood design.

For this review the original rest meshes were re-rendered read-only
(`--factory-startup --disable-autoexec`, same neutral rest state, same clay,
sun rig and orthographic camera model as the plates) at matched scales and
views. Output is **outside the repo** and is not for redistribution:
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/vulva-review-14/renders/`
(script beside it: `render_reference_vulva_views.py`). Views per female
subject: front 0.06 H, 3/4 35°, clitoral zoom 0.032 H, under 24°/−32°,
low-front 12°/−16°, lateral 90°, perineum rear/under; Nicole: front, 3/4,
clitoral zoom. Vicky's tight front image calibration: 1000 px = 0.06 H =
106.36 mm → 0.1064 mm/px; clitoral zoom 1000 px = 0.032 H = 56.73 mm →
0.05673 mm/px (1‰ H = 31.25 px). Only derived numbers are in this doc and
`figures/vulva/vr14-measurements.json`.

### Our renders (committed, our own mesh)

New `crates/foreplay-people/examples/vulva_review.rs` (same CPU rasteriser,
light rig, 2× supersampling, AO radius and `Person` recipe as `pelvic_study`:
`PersonRecipe::woman(12, 1.66, 60.0)`, nude, `animate(Idle, 0)`, layer
`place()`d on the animated welded skin, body aperture triangles hidden as in
`Person::mesh`). Renders go to an `OUT_DIR`; the committed copies are under
`docs/people/figures/vulva/vr14-*`.

| file | state | az°, el° | vertical span | px → mm/px |
|---|---|---|---|---:|
| `vr14-natural-front.png` | neutral | 0, 2 | 0.56 m, centre 0.515 H | 1000 → 0.560 |
| `vr14-closeup-front.png` | neutral | 0, 2 | 0.06 H = 99.8 mm | 1400 → 0.0713 |
| `vr14-closeup-three-quarter.png` | neutral | 35, 2 | 0.06 H | 1400 |
| `vr14-closeup-lateral.png` | neutral | 90, 0 | 0.06 H | 1400 |
| `vr14-under.png` | neutral | 24, −32 | 0.06 H | 1400 |
| `vr14-low-front.png` | neutral | 12, −16 | 0.06 H | 1400 |
| `vr14-clit-zoom-front.png` | neutral | 0, 2 | 0.032 H = 53.23 mm | 1200 → 0.04436 |
| `vr14-clit-zoom-three-quarter.png` | neutral | 35, 2 | 0.032 H | 1200 |
| `vr14-clit-zoom-lateral.png` | neutral | 90, 0 | 0.032 H | 1200 |
| `vr14-clit-zoom-under.png` | neutral | 24, −32 | 0.032 H | 1200 |
| `vr14-open-front.png` | spread 1, open 1 | 0, 2 | 0.06 H | 1400 |
| `vr14-open-three-quarter.png` | spread 1, open 1 | 32, 2 | 0.06 H | 1400 |
| `vr14-open-under.png` | spread 1, open 1 | 24, −32 | 0.06 H | 1400 |
| `vr14-perineum-rear.png` | neutral | 180, 0 | 0.11 H, centre y_pubis −0.055 h | 1200 |
| `vr14-perineum-under.png` | neutral | 20, −55 | 0.11 H, same centre | 1200 |

Derived sheets: [`vr14-contact-sheet.png`](figures/vulva/vr14-contact-sheet.png)
(12 labelled views), [`vr14-gap-map.svg`](figures/vulva/vr14-gap-map.svg)
(our clit zoom annotated with measured numbers / priorities),
[`vr14-measurements.json`](figures/vulva/vr14-measurements.json) (all
numbers below, ours + reference-derived).

**Is the p12 gallery stale?** No. At this HEAD, `pelvic_study` reproduces
all four `p12-*` files byte-for-byte (same SHA-256), including
`p12-neutral-closeup.png` = `woman_vulva_closeup.png`
(sha256 `7871d9170e03071abf657d8a218adcf80abcc090418d8323f6bb769ac022db89`).
The review renders therefore show the same accepted mesh, at the extra
views/scales.

## Measured present state (built mesh, neutral unless stated)

- grid 121 × 161 = 19 481 + 174 extra (3 × 58-vertex rings) = 19 655 verts /
  38 440 tris; `h` = 1.6634 m; y_pubis/h = 0.5061; grid x ±35.76 mm (43‰),
  t ∈ [−0.028, +0.030].
- built-mesh clitoral residual component: **3.23 × 12.69‰ (5.36 × 21.10 mm,
  144 verts)** — the pass-12 gate's number. Open state: **2.51 × 5.08‰
  (4.17 × 8.44 mm, 86 verts)**.
- residual row peaks (x mm, residual mm):
  t −13‰: ±5.4, 3.08 · −10.8: ±4.8, 1.31 · −9: ±4.2, 1.90 · −7: ±4.2, 2.07
  · −5: ±3.6, 1.63 · −3: single centre 0.90. centre residual at −7‰ is
  **−0.39 mm** (the centre is a trough, unlike the reference midline).
- boundary loops `[58, 560]`: cut ellipse 6.30 × 3.99‰ (10.48 × 6.63 mm);
  visible rim q-ring 0.82× (8.59 × 5.44 mm); **deepest throat ring
  10.46 × 5.91‰ (17.39 × 9.84 mm)**; 3 body triangles hidden under the cut.
- `PelvicState {labial_spread: 1, vestibule_open: 1}`: boundary loops still
  `[58, 560]`, same cut, same deepest ring, same 3 hidden triangles, same
  centre t = −0.01338 — **the hole does not change at all**. The surrounding
  field moves (minora lobe at t −13‰ goes ±5.4 → ±9.5 mm, 3.08 → 2.38 mm;
  some vestibule relief changes), which is why the render looks "more open".
- back-facing triangles (n_z < 0, front view) in the clit window: **0 of
  1665 grid triangles** (36 of 69 extra-loop triangles are back-facing —
  those are the collar/throat). Reference Vicky "Clitoris" group:
  **33.1 % back-facing** (468 tris), minora group 32.6 % (307 tris).
- layer bottom row t = −0.028; tet anal anchor t = −0.055 → **44.9 mm /
  27.0‰ gap** below the layer; the layer has no anus/perineum geometry.
- tint: 240 grid verts tinted; collar ring tint .94/.84/.82, throat hard-
  coded .55 then .4675 (×.85). In `vr14-closeup-front.png` at the x=700
  column: throat/interior luminance 117–121/255, collar/lower rim
  152–163, nearby skin 65–95 → the "hole" renders **brighter than the
  surrounding skin**, not as a shadowed lumen.

## Reference re-read (calibrated, Vicky; Mandy identical to ~0.1 mm)

**Front BVH depth map** (orthographic rays −Y, 0.1 mm grid, 12 mm box-mean
high-pass, + = forward, mm). This is the key correction: the midline is the
maximum, the ±4 mm columns are the grooves.

| height rel. clit centre | midline | x = −4 mm | x = +4 mm |
|---|---:|---:|---:|
| z = 0 (clit-group centre) | **+2.83** | −3.85 | −3.81 |
| z = +4 mm | +1.78 | −2.53 | −2.53 |
| z = +8 mm | +1.22 | −0.44 | −0.43 |
| z = −4 mm | **+4.59** | −3.39 | −3.24 |
| global max | 5.46 mm | | |

Mandy: z0 +2.89 / −3.89 / −3.87; z+4 +1.79 / −2.59; z+8 +1.17 / −0.52;
z−4 +4.70 / −3.46 / −3.32; max 5.50. Same answer.

From the tight ortho pixels (`vr14` calibration above; ±0.3–0.4 mm reads):

- **visible fold complex** front: 12.2 mm wide × 18.3 mm tall =
  **6.9 × 10.3‰**. This is the silhouette a viewer sees; it is *not* the
  6.49 × 13.87‰ vertex-group bbox (the weighted patch spans both grooves +
  mound + apices / deeper vertices). **Discard 6.8 × 13.66‰ as a hood
  target.**
- **hood / prepuce** = the top of the central mound: z ≈ 0…+7 mm →
  length ≈ **7 mm (4.0‰)**, base width ≈ 6–7 mm (3.5–4.0‰), projection
  +1.2 → +2.8 mm. It is not a separate oval; no ring exists.
- **glans** = the lower, most projecting central bulge, z ≈ −1…−6 mm:
  ≈ 6 mm wide × 5 mm tall (3.4 × 2.8‰), projection **+4.6 mm**. It is the
  low/frontmost part, not a tall plug, and is not sharply outlined in these
  clay plates.
- **labia minora**: the lower flanking lips of the mound; visible lip
  length from groove onset (~z +5 mm) to fourchette (~z −11 mm) ≈
  **16–17 mm → 9.0–9.6‰** — 2× the 4.55‰ vertex-group bbox, which only
  covers the lowest ~8 mm (`Labia_Minora_*` z = 501.9…506.5‰ vs clit-centre
  508.9‰). Free-edge width ≈ 2–3 mm (1.1–1.7‰); crest half-spacing 4 mm.
- reference **anus** exists: Vicky `Anus` group 402 verts (29.5 × 49.6‰,
  sub-bands e.g. `Anus_Left` 5.63 × 15.07‰), a visible pucker at
  **z ≈ 0.505 H** (about 7 mm below the clit centre), with the perineum
  between it and the fourchette. The perineum-under re-render shows the
  vulva slit and the anus star together.
- ray overlap (front, second surface <6 mm behind first, 0.12 mm pitch):
  Vicky vulva window 36.0 mm² (1.6 % of hits), clit window 18.88 mm²
  (12.0 %); Mandy 37.0 / 18.49 mm²; Nicole 46.6 / 22.88 mm². Ours: **0**
  (single-valued height field).
- normal census: Vicky Clitoris 468 tris, 33.1 % back-facing (n_y > 0.1 in
  the plate convention), 77.8 % downward; Labia_Minora_Left 32.6 %
  back-facing; Labia_Majora_Left 8.5 %. Nicole clitoris 35.1 %.

## What the views actually show

- **Reference front / clit zoom** (Vicky, Mandy): a tight vertical fold
  complex, no hole. A soft central mound sits on the midline; its flanking
  grooves are the two dark vertical lines (it is *not* two raised ridges).
  Soft thin lips taper up into the mound. Nicole: one low central
  protrusion, two small nubs, least detail of the three.
- **Reference low-front / under**: a thin lip curled over a small glans with
  a dark cavity under it; under view shows the lip's underside. This is the
  undercut the height field cannot produce.
- **Reference 3/4**: the complex barely protrudes from the surrounding
  skin; the folds read as low drapery, not as a freestanding ring.
- **Our neutral front**: tall horseshoe of two raised bands; below it the
  two blunt minora lobes; smooth glans dome between; then the big oval
  aperture with a wide flat collar and bright disc. Centre of the hood rows
  is a trough, not a mound.
- **Our 3/4 / low-front / under**: every part is a convex bump; at grazing
  angles the hood is an open-ring ribbon with a gutter, the collar is a
  raised lip and the throat a cup. No cavity under any free edge.
- **Our open/spread**: looks "more open" only because the surrounding
  lobes spread; the hole geometry and boundary are bit-identical to neutral
  (numbers above).
- **Our perineum-under**: vulva above, then plain skin; no pucker, no
  raphe, no perineal contour. Rear view: no anus.

## Ranked gaps (prioritised; evidence → likely fix → go/no-go)

### 1. Hood is a closed band around the glans, not a hood over it (P1)

- **Evidence:** rows t −10.8…−5‰ have two residual peaks (x ±4.8 → ±3.6 mm,
  1.3–2.1 mm) with a centre trough (−0.39 mm at −7‰). Reference is the
  opposite sign (midline +2.8 mm, ±4 mm −3.9 mm). Temporary experiment:
  hood scalar ×0.04 removes **only** the upper twin peaks and collapses the
  clit residual component 3.23 × 12.69‰ → 2.51 × 5.08‰. Visual: the tall
  ring disappears, the lower lobes remain.
- **Code:** `crates/foreplay-people/src/pelvic.rs:653–668` — `harc` ellipse
  band, `hang`, `pleat`, `top_soft`; glans `674–680`. The closed support
  exists because `hr` is an ellipse ring `|hr−1| < band`; pass 13's band
  taper cannot fix a closed support.
- **Fix:** delete the ring term. Put a **solid central mound** in the height
  field: single maximum on x = 0, apex near z = +4…0 mm, protrusion 1.2–2.8
  mm above the ±4 mm grooves (reference numbers), merging into the glans
  below. Then (gap 2) add the thin hood shell on top of this mound.
- **Go/no-go (built mesh, not constants):** at t = −7‰ (5.5 mm above the
  clit centre) the midline residual minus the max |x|∈[2.5, 6] mm residual
  must be **≥ +3.0 mm** (reference ≈ +4.3 mm at z+4…+6); at t = −3‰ ≥ +1.0
  mm. No row in t ∈ [−10.8, −1]‰ may have its strongest residual maximum
  off the midline. Flood component must not collapse to ≤5‰ high.
- **Old gate status:** `clitoral_complex…` (tests/people.rs:1116) passes
  unchanged because it reads constants; `clitoral_relief…` (:1165) would
  fail after the lead's ×0.04 experiment because it measures the minora
  remnant — see Gate audit.

### 2. No undercut — hood or minora — because the layer is z = f(x, y) (P2)

- **Evidence:** 0 / 1665 grid triangles back-facing in the clit window;
  reference Clitoris 33.1 %, minora 32.6 % back-facing; 18.9 mm² (clit
  window) / 36.0 mm² (vulva window) front ray double-hits within 6 mm in
  Vicky. The under/low-front reference renders show the curled lip and the
  dark cavity; ours shows only convex bumps (same views).
- **Code:** the whole thickness is in the `f +=` terms (`pelvic.rs:543–740`)
  with `p = hit.point + [0,0,lift]`. A scalar height field can never
  overhang. There is **no** separate layer surface after the 121×161 grid
  except the collar/throat.
- **Fix:** after gap 1, add one explicit two-sided **hood shell** rooted on
  the central mound (or on the hood crest grid vertices), spanning only the
  glans top (~|angle| ≤ 100–110° of the glans, not a full ellipse); free
  edge curled forward/down over the glans with ~1 mm clearance, rolled
  edge, real underside face. Add the minora free-edge shell the same way
  (own curtain grid, root on the sulcus, free edge as a lip). Do not attach
  a floating ribbon to the old ring (pass 9's cat ears); root it on the
  mound with a continuous seam, and check silhouette + undercut, not only
  manifold counts.
- **Go/no-go (new gate, layer-only BVH):** front-view double-hit area in
  the clit window **≥ 8 mm²** with separation < 6 mm (ref 18.9; median
  0.8–2.5 mm) and **≥ 20 %** of the clit-window triangles back-facing
  (ref 33 %); no non-manifold interior edges; the under/low-front render
  must show the lip occlusion. Self-intersection check with the glans
  (clearance ≥ 0.3 mm).

### 3. Minora are two large lobes — the other "wings" (P3)

- **Evidence:** t −13‰ peaks ±5.4 mm @ 3.08 mm, unchanged by hood ×0.04.
  Minora scalar ×0.04 removes those and leaves only the hood ring (clit
  component → 1.43 × 8.34‰). Current design: span 5.6‰ vs visible reference
  9–9.6‰; width 4.0‰ vs free-edge 1.1–1.7‰. The gate's "reference 4.5‰"
  came from a vertex-group bbox that covers only the lowest 8 mm of the
  visible lip.
- **Code:** `pelvic.rs:621–650` (`tv2`, `env2`, `c2`, `w2`, `min_amp`,
  `f += min_amp*env2*latp2`); constants at `57–58`; gate at
  `tests/people.rs:1141`.
- **Fix:** change the target to **9.0–9.6‰ visible lip** (half-span
  0.0045–0.0048 h, not 0.0028), cut half-width 0.0020 → ~0.0012–0.0015 h,
  and give it a cusped free edge (small shell or a sharp inner-valley
  crease), not a broad Gaussian lobe. Keep the apex converging.
- **Go/no-go (built mesh):** visible lip length 8.5–9.6‰, free edge
  1.1–1.7‰; lip crest residual ≥ 1 mm over the sulcus; lobe "fat width"
  (footprint at half height) ≤ 3 mm; a ray double-hit exists under it.
  Do not substitute the 4.5‰ group bbox.

### 4. Neutral introitus is a 6.3 × 4.0‰ through-hole; open/spread does nothing (P4)

- **Evidence:** boundary loop `[58, 560]` with identical extents
  (x ±8.70 mm / 9.84 mm; centre t −0.01338) in neutral and
  `{labial_spread:1, vestibule_open:1}`; same 3 hidden body triangles.
  `PelvicState` only changes surrounding `f` terms (minora lobes move out).
  Reference neutral is a closed slit. `ap_rx/ap_ry` (`pelvic.rs:783–784`)
  are state-independent. Gate `vulva_introitus…` asserts only existence/
  alignment.
- **Fix:** make the aperture cut state-driven: at state 0 close it to a slit
  (or ≤1.5 mm), at open 1 dilate and deepen it; adapt the boundary loop
  and triangle cutoff consistently; make `ap_rx/ap_ry` functions of
  `state.vestibule_open` (and spread as appropriate). This is also the
  state whose tet side already has `pelvic_opening_gate` — connect the
  visible aperture to that.
- **Go/no-go:** neutral inner-loop width ≤ 1.5 mm (or closed seam);
  open/neutral enclosing area ratio ≥ 2.0; or gate ≥ 5 % mean-|x| radial
  change on the loop between states; keep `[58,560]` one loop and the tet
  ring alignment passing in both states.

### 5. Collar/throat: flared funnel, bright cap, facets, flat disc (P4/P5)

- **Evidence:** deepest throat ring 17.39 × 9.84 mm = **1.66× the cut width**
  (cut 10.48 × 6.63 mm); it is the first canal ring at station 1 (radius
  0.00524 h vs 0.00315 h at station 0, `pelvic_system.rs:158–190`). The rim
  skirt goes from the boundary to a 0.82× q-ring and then flares to the
  canal ring, giving the wide flat "cap" top and the jagged petals at the
  bottom. 36 / 69 extra-loop triangles face backwards. Hard-coded tint .55 →
  .4675 on the throat, .94 collar. Sampled luminance (above): interior
  117–121, collar 152–163 vs skin 65–95 → brighter than skin. Screenshot
  `vr14-gap-map.svg`.
- **Code:** `pelvic.rs:870–990` (boundary snap, q-ring, throat rings, tint),
  `tint_shade` at :947 and :978.
- **Fix:** make the tunnel near-parallel (do not flare to the station-1
  radius behind the rim); keep one smooth rim loop; drop the flat "cap"
  skirt; shade the throat with a depth falloff (darker than the rim) and
  remove the hard-coded bright ring tint; smooth boundary turn distribution
  (the 58-vertex loop can stay).
- **Go/no-go:** deep ring width ≤ 1.15× the cut width; no extra-loop
  triangle backfacing in the front view after smoothing; boundary turn
  angle max < 60°; rim max luminance ≤ local skin max in the fixed render;
  throat tint < 0.7. Do not let these get into the undercut test (new
  layer BVH should exclude the throat).

### 6. Anus / perineum missing (and the tet anchor may be misplaced) (P5)

- **Evidence:** layer bottom row t = −0.028; tet anal anchor t = −0.055 →
  **44.9 mm** gap, 0 geometry below. Reference has `Anus` groups (402
  verts) and a visible pucker at z ≈ 0.505 H, **only ~7 mm below the
  clitoral centre** (the perineum-under view shows vulva and anus
  together). Relative to the clit centre, our anchor (t −0.055 vs clit
  centre t −0.0108 → 73.5 mm below it) is ~66 mm further down than the
  reference's anus. Check the anchor before trying another cut; the layer
  grid does not even reach t −0.055.
- **Code:** `foreplay-anatomy/src/pelvic_system.rs:631` (`an0 = [0,
  y0 − 0.055h, z0 − 0.030h]`); layer grid extent `pelvic.rs:521–524`
  (`y_bot = y_pubis − 0.028h`).
- **Fix:** after the shell work, subdivide the sparse local body triangles
  around the **corrected** anal anchor before cutting the boundary loop,
  extrude to the tet ring, add radial pucker and perineal raphe; the layer
  grid must include that area or the surface cut must be a separate body
  patch. Do not resurrect the apron sheet.
- **Go/no-go:** a closed anus boundary loop at the reference-equivalent
  point (~7 mm below clit centre, posterior), radial crease depth ≥ 0.5 mm,
  max triangle edge < 2 mm after subdivision, pucker visible in the
  perineum-under render and a real `Anus`-like vertex set exists with
  extent. Gate: non-empty external anus/perineum group + visible pucker.

### 7. Tint / shading reads wrong at the introitus (P6)

- Covered in 5: bright cap and disc, collar tint. Reference plates are clay
  (no tint target) — so only the relative luminance reading (hole brighter
  than skin) is evidence. Wants the darker, depth-graded lumen described
  above. Also the gridded layer (121·161, 0.6 mm spacing) shows faceted
  collar with 0.6 mm grid → the smoothness of the boundary loop and a
  slightly refined rim tessellation help.

## Gate audit — do the numeric gates measure the right thing?

| gate | what it really measures | what it cannot see |
|---|---|---|
| `clitoral_complex_and_labia_envelopes_match_the_measured_reference` (`tests/people.rs:1116`) | **arithmetic on the constants** (`clit_w = 2·max(rx(1+band), glans_rx)`, `clit_h = ry(1+band)+glans_ry` = 6.80 × 13.66‰; minora 2·span; majora 2·half_w) — no mesh is read | any silhouette: wings, sign of the midline, undercut. It passes with the hood ring untouched. It also copied vertex-group bboxes as anatomical truth (minora 4.5‰ = an 8 mm patch of a 16 mm visible lip; hood target = whole complex). Constants pass → gate is tautological. |
| `clitoral_relief_envelope_is_measured_from_the_built_mesh` (`:1165`) | bbox of the 4-connected residual > 0.00024h component (11×11 box mean, seed max) — 3.23 × 12.69‰ now. **State-dependent:** in open state it gives 2.51 × 5.08‰ and would fail its own h > 10‰ gate. Hood ×0.04 → 2.51 × 5.08‰ too (it then measures only the minora). | shape beyond a bounding box; a closed ring vs a mound; twin ridges; any overhang; the correct structure gets penalised (a correct mound of 10‰ may pass; a ring 12.7‰ does). It mixes hood and minora in one component; no separate minora measurement exists. |
| `vulva_surface_has_meatus_and_reading_labia` (`:828`) | meatus dip < −0.25 mm; majora peak lateral of minora at one row | minor: the minora convergence measurement is dead code (`let _ = (top, low)`), no sulcus depth requirement, no lip shape. Passes for the lobes. |
| `vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring` (`:942`) | hole exists, one loop, first canal ring on the circle, tet alignment | size vs reference in neutral, state response, flare (deep ring is 1.66× cut width), the collar/facets. State not tested at all. |
| `pelvic_skin_coupling_gate` (`foreplay-render/tests/…:140–200`) | mean \|x\| of a fixed skin band shrinks ≥5% on tet activation | any baseline shape criterion (it's a coupling response test, fine for its purpose). |
| `pelvic_opening_gate` | tet opening | external surface (above). |
| — | **none** for hood undercut / overlap, anus / perineum surface, tint/facets, state-dependent aperture | the six visible problems in this report all fall through these. |

**What to add (built mesh, cheap):**
1. **midline sign test** — for t ∈ [−10.8, −1]‰ the midline residual must
   exceed the strongest off-axis groove residual by ≥ 1.5 mm (target ~4
   mm at −7‰). This one would have refused the current accepted mesh.
2. **overhang** — BVH of the layer only (exclude throat): front double-hit
   area ≥ 8 mm² in the clit window, median separation 0.8–2.5 mm; ≥ 20 % of
   clit-window triangles back-facing. (current: 0 / 0 %)
3. **aperture state** — loop area open/neutral ≥ 2 and neutral width
   ≤ 1.5 mm.
4. **no flare** — deep ring width ≤ 1.15× cut width; collar backfacing = 0.
5. **anus** — external pucker group and loop present.
6. **minora built-mesh** — measure the lip, not the constant; length
   8.5–9.6‰, free edge 1.1–1.7‰.

## Priorities the sculpt agents should follow

1. **P1 — remove the ring, build a midline mound.** Delete/rewrite
   `harc` band (`pelvic.rs:653–668`) into a single central mound matching
   the reference sign and protrusion (t = −7‰ midline ≥ off-axis + 3 mm).
2. **P2 — thin hood shell** on the mound with real free edge and back face
   (not a full ellipse ribbon); pass overhang BVH gate.
3. **P3 — labia minora thin lips**, visible length 9–9.6‰, free edge
   1.1–1.7‰, crests at ±4 mm — not ±5.4 mm 3 mm domes.
4. **P4 — introitus state**: neutral closed slit, open truly opens the
   loop; remove the 17.4 mm funnel disc and bright collar.
5. **P5 — anus/perineum** after the shell: check the anchor (currently
   ~66 mm too low relative to the clitoris vs reference), local-subdivide,
   cut, pucker, raphe.
6. **P6 — gates**: add the five built-mesh checks above; **stop using
   vertex-group bbox 13.9‰ as a hood target and 4.5‰ as a minora target.**

## Reproduction

```bash
cd .worktrees/genny-visual-review
CARGO_TARGET_DIR=$PWD/target cargo run --release -p foreplay-people \
  --example vulva_review -- /tmp/vr14/review
# prints the metric table, writes the 15 vr14-*.png (copy to figures/vulva)
CARGO_TARGET_DIR=$PWD/target cargo run --release -p foreplay-people \
  --example pelvic_study -- /tmp/vr14/pelvic_study   # p12 regression (sha equal)
```

The Blender reference re-renders and the depth/ray/normal probes are in
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/vulva-review-14/`
(scratch, not committed; script `render_reference_vulva_views.py`). The
temporary perturbation edits (hood scalar ×0.04; minora scalar ×0.04) were
reverted before any commit; no anatomy source is changed in this branch.

**Tests run (this HEAD):**

- `cargo test --release -p foreplay-people --test people` → **25 passed**, 0 failed
  (12.37 s) — includes the constant envelope gate, the built-mesh clit gate,
  the meatus test and the introitus cut test.
- `cargo test --release -p foreplay-anatomy --test pelvic_system` → **4 passed**
- `cargo build --release -p foreplay-people --example vulva_review` → clean;
  `cargo run` prints the metric table and writes the 15 `vr14-*.png`.
- `cargo run --release -p foreplay-people --example pelvic_study` → p12
  reproducibility check (four files byte-identical).
- The `pelvic_opening_gate` / `pelvic_skin_coupling_gate` runs were started
  but were still waiting on the shared cargo target lock at the review
  timebox; they are not claimed as re-run here. (Pass-12 reported coupling
  .8641 and opening 5/5; the tet code was not changed by this review.)

**Commit:** `a1a952fe` — review renderer, report, numbers, 15 renders,
contact sheet, gap map. The pass-17 addendum below is a following commit.

## Files added

- this report
- `crates/foreplay-people/examples/vulva_review.rs` (new review renderer)
- `docs/people/figures/vulva/vr14-*.png` (15 current renders), `vr14-contact-sheet.png`
- `docs/people/figures/vulva/vr14-gap-map.svg` (our render, annotated)
- `docs/people/figures/vulva/vr14-measurements.json`


---

## Addendum — pass-17 candidate `a308479e` (`codex/genny-hood-shell`) go/no-go

Reviewed the four p17 images (`p17-neutral-closeup.png`,
`p17-neutral-under.png`, `p17-open-closeup.png`, `p17-open_three_quarter.png`
in `.worktrees/genny-vulva-perfection/docs/people/figures/vulva/`), the pass-17
diff in `pelvic.rs` / `tests/people.rs`, and the pass-17 doc. The candidate
replaces the hood band, minora crest and glans plug with one longitudinal
central mound + ±4 mm groove and a low glans bump.

**Verdict: CONDITIONAL GO as the new scalar base — not a final vulva
acceptance.** The direction is right and the specific defect of this report's
G1 (twin raised ridges, wrong sign) is fixed. Accept it for the next pass and
do not revert to p12. Do not close the vulva.

What is verified:

- the tall horseshoe twin-ridge and the two minora lobes are **gone** from the
  p17 close-up; a single central mound reads on the midline; the depth sign
  now matches the reference (midline max, ±4 mm grooves).
- p17's new gate (`single_mound_depth_profile_matches_reference`) measures
  actual built heights mid−side at z = 0 / +4 / +8 / −4 mm against the
  reference values I derived (6.7 / 4.4 / 1.7 / 8.0 mm) and its printed
  measurements 6.69 / 4.42 / 1.71 / 8.01 mm are within ±0.35 mm. This is the
  first gate in this series that measures a shape quantity rather than a
  constant or a bbox. It is a real improvement.
- the old envelope shape is not silently endorsed by the depth gate (it
  replaced the old built-relief test); the old constant envelope test is
  still present, however — see below.

What still blocks acceptance (ordered):

1. **Global row max (own honest exception in p17).** At z = +4 and +8 mm the
   global row max is the majora shoulder at x ≈ −7 mm, 0.7–1.3 mm above the
   midline. My reference BVH depth map says the midline is the global max at
   all four rows (there is no such shoulder: at z+4 the ±4 groove is −2.53,
   midline +1.78; x≈−7 is about −0.1). So a residual outside shoulder still
   dominates. The p17 test computes `imax` and then throws it away
   (`let _ = imax;`) — the comment says “midline must be the row max” but
   nothing asserts it. Make the assertion real (or narrow the window and
   separately cap the majora shoulder), e.g. for t ∈ [−10.8, −1]‰ the global
   row max must be within |x| < 2.5 mm and ≥ 0.7 mm above the x≈±7 mm
   shoulder.
2. **Plateau artifacts.** The new `interp` profile is piecewise linear with
   knees at z = +8, +12, +16 mm and the groove uses `.max(0.0)` — the
   p17 neutral close-up shows two light rectangular flat tops at z +8…+16 and
   a flat-topped slab; the top seam is visible at most zoom levels. Use C1
   interpolation (smooth cubic / smoothstep / Gaussian) and avoid the
   hard-clipped flat base; then check max curvature jump and that no ≥2 mm
   straight plateau exists at z > +6 mm.
3. **Undercut / shells still absent.** p17 is still a height field: no
   back-facing triangles, no front-view double-hit, no cavity in the
   `p17-neutral-under` image (it shows the same convex mound and collar
   skirt). No minora free edge either: p17 removed the two lobes but did not
   put the reference **9.0–9.6‰ × 1.1–1.7‰ thin lip** in their place. Next
   pass: thin hood shell over the mound (go/no-go ≥ 8 mm² front double-hit,
   ≥ 20 % back-facing in the clit window, median separation 0.8–2.5 mm) and
   thin minora lips. Do **not** revert to a full ellipse band.
4. **Introitus/collar unchanged.** `ap_rx`, `ap_ry`, `inside_ap` are still
   constants (p17 diff touches nothing there), so my earlier state audit
   stands: neutral and open boundary loop are the same `[58, 560]`; cut
   6.30 × 3.99‰; deepest ring 10.46 × 5.91‰ (17.39 × 9.84 mm = 1.66× the cut
   width); bright flat cap/disc and jagged petals remain exactly as in the
   p17 images. Note the p17 doc itself says the open-state audit was not run.
5. **Anus/perineum absent** — unchanged; and the anchor check from gap 6
   still applies (our tet anal anchor is ~66 mm too low relative to the
   clitoris vs the reference's visible anus at z≈0.505 H, ~7 mm below the clit
   centre).
6. **Gate hygiene.** The old `clitoral_complex_and_labia_envelopes…` test is
   still green and still named “measured reference” while its 6.8×13.66‰
   describes the retired whole-complex silhouette; it should be deleted or
   renamed to a legacy constant note (do not let it mask the new depth gate).
   The new gate: add absolute midline protrusion (not only mid−side), probe
   more z rows (e.g. −8…+12), turn the dead row-max check live, and add the
   overhang and state-aperture gates from the Gate audit above.

**Bottom line for acceptance:** p17 is a clear directional win over p12 —
wings are gone, the mound/groove profile matches the reference at four
stations — so take it as the base. It is not done: global-max shoulder,
plateau seams, no undercut/minora lips, unchanged 6.3×4.0‰ hole + bright
collar/17.4 mm disc, no anus, and two dead/incomplete gates.

---

## Addendum 2 — vertical landmark heights and anus correction (2026-12-23)

**Method.** Reference Vicky/Mandy in ‰ of body height H. Sources: the 0.06H
and 0.032H tight front renders, the BVH front-depth map (0.1 mm grid, 12 mm
box-mean high-pass), and the vertex-group z distributions re-measured from
the evaluated rest meshes. Our built mesh: absolute ‰ = 0.50607 + t
(y_pubis/h = 0.5061, H = 1.6634, seed 12). ±0.3–0.5 mm unless noted.

### Reference landmarks (‰ H; mm = ×1.77274 for Vicky)

| landmark | Vicky ‰ | Vicky mm | Mandy ‰ | how measured |
|---|---:|---:|---:|---|
| clitoral-group bbox centre | 508.90 | 902.3 | 507.30 | `Clitoris` group z mid (ref value used in the pass-14 brief) |
| glans centre (most projecting midline) | **505.35** | 895.9 | 503.81 | front BVH midline protrusion max, z = −6.3 mm rel group centre (Mandy −6.2) |
| glans extent (front) | 504.4–506.1 | | 502.9–504.6 | where midline protrusion stays > ~4 mm |
| urethral meatus centre | 504.4 (est) | | 502.9 (est) | Nicole's `urethra1` group centre is 0.93‰ below her glans centre → applied; not visible in the Vicky/Mandy clay |
| introitus top | 506.46 | 898.0 | 504.88 | `Labia_Minora_*` group z max (closed slit: the only measured boundary) |
| introitus centre | 504.19 | 894.0 | 502.64 | midpoint top/bottom |
| introitus bottom | 501.91 | 889.9 | 500.39 | `Labia_Minora_*` z min |
| fourchette | 502.75 (501.9–502.8) | 891.3 | 501.17 | lowest finite midline surface in depth map; group z min 501.91 |
| perineal body | 508.2 | 900.8 | 506.5 | midpoint fourchette ↔ anus centre |
| **anus centre** | **513.6** | 910.4 | **511.9** | mean of `Anus_Left/Right/Top/Bottom` core group z means (quadrant means 513.61/513.55/514.92/512.41 Vicky) |
| anus core span | 512.4–514.9 | | 510.7–513.1 | quadrant means |

**Correction to the anus claim.** The reference anus is **not ~9 mm below the
clit centre**. Its core centre is **513.6‰** (Vicky; 511.9 Mandy) — that is
**4.7‰ = 8.4 mm ABOVE the clitoral-group centre 508.9‰**, and **8.3‰ = 14.7
mm above the glans centre 505.3‰**. The earlier “0.505 H pucker” was a
mis-read of a lower cleft fold: the broad 402-vertex `Anus` group (mean
529.9‰, median 518.9‰) is contaminated by gluteal skin — use the
Anus_Left/Right/Top/Bottom core. The 0.514H perineum-rear render is
consistent with an anus at the image centre, not at its lower fold. The
perineal body is the midpoint 502.75↔513.6 = 508.2‰; the perineum runs
**up** from the fourchette to the anus (10.9‰ = 19.3 mm).

### Our built mesh (absolute ‰ H via y_pubis 0.5061)

| landmark | ‰ H | mm (H=1.6634) | t in pelvic.rs |
|---|---:|---:|---|
| clitoris parameter/glans centre (g2 centre) | **495.3** | 823.7 | t −0.0108 |
| glans extent | 492.1–498.5 | | ±0.0032 h |
| urethral meatus centre | 490.3 | 815.4 | t −0.0158 (range 489.0–491.5) |
| introitus centre | **485.6** | 807.7 | t −0.0205 |
| introitus cut top / bottom | 487.6 / 483.6 | | ap_ry 0.001995 h |
| visible rim q-ring top / bottom | 487.2 / 483.9 | | 0.82× apex ellipse |
| deepest throat ring top / bottom | 488.5 / 482.6 | | 9.84 mm tall loop |
| fourchette (form centre) | 476.9 | 793.2 | t −0.0292 |
| grid bottom row (clips fourchette) | 478.1 | | t −0.028 |
| perineal body (mid fourchette–anchor) | 464.0 | 771.9 | derived |
| anus / tet anchor | **451.1** | 750.3 | t −0.055 |

### Gaps and what to move (Vicky reference − ours, ‰ H)

| gap | Δ ‰ H | mm @ H 1.7727 |
|---|---:|---:|
| glans centre | **+10.0** (ours 495.3 → 505.35) | +17.7 |
| urethra centre | +14.1 | +25.0 |
| introitus centre | +18.6 | +33.0 |
| fourchette | +25.8 | +45.7 |
| anus centre | **+62.5** (451.1 → 513.6) | +110.8 |
| glans → introitus centre | ours 9.7, ref 1.2 → **compress 8.5** | 15.1 |
| glans → fourchette | ours 18.4, ref 2.6 → **compress 15.8** | 28.0 |
| fourchette → anus | ours −25.8 (below); ref **+10.9 above** → flip and shrink | 65.1 |
| glans → anus | ours −44.2 below; ref **+8.3 above** | 93.1 |

**Recommendation.** (1) Shift the vulva complex up by ~10‰ H (so glans is at
0.5053; the clitoral group centre then at 0.5089 and the top ≈0.512). (2)
Compress the glans→fourchette span from 18.4‰ to ~2.6‰ (glans→introitus
1.2‰, introitus→fourchette ~1.4‰): i.e. all the lower landmarks move up:
urethra 504.4, introitus centre 504.2 (top 506.5, bottom 501.9), fourchette
502.75. (3) The anus anchor must move from 451.1 to **~513.6**, which is
**above** the fourchette (perineal body 508.2, perineal length ~10.9‰), not
below it: the current t −0.055 h is **~66 mm too low relative to the
clitoris** (using our clit → ref anus) and the whole 451→451+62.5 shift
points the perineum the wrong way. Relative to our `y_pubis` (0.5061 H) the
reference puts glans −0.7‰, introitus −1.9‰, fourchette −3.3‰, anus
**+7.6‰**. (4) Do not trust the 402-vertex Anus broad group; quote the
quadrant core. (5) The urethra is an inference (±1 mm); the introitus
top/bottom are a minora-group proxy for a closed slit — neither is a hard
independent measurement from the clay.

---

## Addendum 2b — moonshot m14 `4bde74f7` vs pass 18/19 (brief go/no-go)

Looked at `docs/people/figures/vulva/m14-neutral-closeup.png`,
`m14-neutral-zoom.png`, `m14-neutral-under.png` (genny-moonshot), the
implementation doc, p18 close-up/under and p18/p19 diffs (p19 has no
images yet — code/doc only; p19 is p18 + aperture/throat changes).

**Accept pass 19 as the base; NO-GO for m14 for now.**

- **m14**: the explicit closed rolled hood shell is a **large rounded
  "jelly-bean/tongue" capsule standing out of the centre** (two forked tips
  at its bottom) — far more prominent than the reference prepuce, with dark
  gaps at its root; it reads more alien than p12. It also fails its own
  depth profile at z+8: doc says −0.44 mm vs reference +1.66 mm (sign
  wrong). **252 self-intersection pairs** is disqualifying for a closed
  shell candidate. Its aperture state response (10.47→17.29 mm) and
  zero-penetration claims are good ideas to carry forward, not a reason to
  accept the shell.
- **p18**: smooth mound (no plateau; smoothstep), global row max enforced
  (`imax == 60`), thin low minora lips; depth 6.60/4.38/1.73/8.05 mm vs ref
  6.7/4.4/1.7/8.0. This is clearly closer to the reference front read than
  m14. **p19** adds the state-reactive aperture (neutral 11.30×6.39 mm,
  open 21.48×12.13 mm, 3.61× area), contracts the throat station-1 to 1.08×
  the cut and darkens it (.40, ring ×.80) — both were on my gap list. Still
  no undercut (height field), neutral hole still bigger than the reference
  closed slit, no anus. Accept as base for the undercut shell next.
- **Next for the accepted base**: a *small, welded, thin* hood shell rooted
  on the p19 mound (not the full m14 capsule; must be non-self-intersecting,
  local overhang only ~18 mm² perimeter-scale, free edge just above glans),
  then anus/perineum at the corrected 513.6‰ anchor.

---

## Addendum 3 — 3D coordinates (x, vertical y, forward depth z) and the perineal wrap

Reference Vicky (H=1.77274 m) after the plate normalisation: x centred, y =
height above feet (mm), **z = forward depth in mm, + = toward the front
(−Blender y), 0 = body depth-bbox centre** (bbox −126.6..+126.6 mm). Our
mesh is in the Rust rest frame (m): y centred at y_pubis 0.8418, z_pubis
0.0717; our body depth bbox is z −0.1409..+0.1870, centre 0.0230 (so our
z −0.023 = centre-relative; all comparisons below use centre-relative).
Our landmarks are from the 121×161 grid rows (updated `vulva_review`
printout); spans from the ellipse/support constants.

| landmark | ref Vicky x,y,z (mm) | ref min/max span (mm) | our (x,y,z) m | our span (mm) |
|---|---|---|---|---|
| clitoral group | mean (−0.1, 894.5, +42.8) | x −5.9..5.6; y 889.9..914.5; z 30.3..67.0 | glans anchor (0, 0.8235, 0.0686) | glans x ±2.41 |
| glans | (0, **895.9**, **+50.5**) | x ~±3; y 894.9..897.0; front z 50.5 | (0, **0.8235**, **0.0686**) → centre-rel +45.6 | y 0.8209..0.8262 (±2.66); z front 0.0686 |
| urethral meatus | (0, 894.2, +49.2) est | Nicole urethra1: x 3.95, y 5.29 wide | (0, 0.8157, 0.0599) → +36.9 | x ±1.20; y 0.8136..0.8178 |
| introitus centre | (0, **893.8**, **+48.9**) | lid: x −7.5..7.0; y 889.8..897.8; z −9.7..44.4 | (0, **0.8079**, **0.0540**) → +31.0 | cut x ±5.24; y 0.8046..0.8112 |
| introitus top/bottom | y 897.8 / 889.9 | | y 0.8112 / 0.8046 | |
| fourchette | (0, **891.2**, **+44.5**) | point; lowest midline front surface | (0, **0.7958**, **0.0409**) → +17.9 | grid bottom y 0.7952 |
| perineal body | mid (0, ~901.2, ~+6.8) | path midpoint; true surface wraps | mid (0, 0.7731, 0.0314) | — |
| **anus core** | mean (0, **911.1**, **−30.9**) | x −9.4..9.4; y 896.9..927.4; z −54.6..−14.9 | anchor (0, **0.7503**, 0.0218) → centre-rel −0.0012 | none (no geometry) |

**Posterior confirmation.** Yes: the reference anus is **posterior**, z_forward
**−30.9 mm** (body-centre-relative; 17.4‰ behind the centre). That is
**81.4 mm behind the glans front** (+50.5) and **75.4 mm behind the
fourchette front** (+44.5). Its vertical rise from fourchette to anus is
only **+19.9 mm** (891.2→911.1) — the perineum is a **~78 mm long underside
arc**, moving 75 mm backward for 20 mm up. It therefore **cannot** be a
front height-field term: our whole height field is z ≈ +0.040..+0.069 at
the vulva and never goes negative; the wrap must be a separate under-surface
on the body.

**Our current frame has the same backward direction but too little depth:**
after centring, our glans is +45.6 (ref +50.5), introitus +31.0 (ref +48.9),
fourchette +17.9 (ref +44.5), anus anchor −1.2 (ref −30.9). Fourchette →
anchor is only −19.1 mm of depth vs the reference −75.4 mm. So the perineal
patch should leave the fourchette at its front (z≈0.065 in the corrected
frame) and wrap to the anus at **z≈−0.006 m** (in our z where body centre
0.023: −0.029 + 0.023), i.e. a 70–75 mm deep, 20 mm rise under-arc between
the legs. Box in our coords (after the Addendum-2 height correction):
x ±12–15 mm, **y 0.836..0.856 m**, **z +0.065 → −0.006 m** (perineal body
around y 0.845, z ≈ +0.030). This region is below the current grid bottom
(y 0.795, z 0.040) and behind the front plane.

**y_pubis / anchor.** Do not move `y_pubis` to chase soft-tissue bbox numbers
— no reference pubis was measured. Its 0.5061 H sits between ref glans
(505.35) and ref clitoral-group centre (508.9); the reference glans is only
−0.7‰ below that level. What must change are the layer offsets: our glans
currently sits −10.9‰ below y_pubis. Re-anchor: glans t −0.0108 → **−0.0007**,
introitus −0.0205 → **−0.0019**, fourchette −0.0292 → **−0.0034**, anus
t −0.055 → **+0.0076** (starting from y_pubis 0.5061; i.e. anus is ABOVE
the pubis). If you also choose to shift y_pubis to 0.5089 H you still need
the same 8.5‰ compress + the anus flip. The tet anus anchor must be moved
from 0.4511 to ~0.5136 H and deepened from z 0.0218 to ~−0.006; then the
perineal patch is the under-arc described above.
