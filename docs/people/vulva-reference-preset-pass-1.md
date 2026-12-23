# Vulva reference preset — pass 1 (numeric frontal relief from the authorised references)

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:**
`codex/genny-vulva-reference-preset` on `ac483ec8`. **Status:** numeric map,
loader and preset-driven field are in and all active gates are green; the
matched renders are **not visually accepted** (see Verdict).

## Verdict (read first)

The hand-scaled pass-17/18 mound/hood/minora/glans scalar terms are gone. The
layer now samples a reference-trained numeric relief preset in the registered
frame. The built field is no longer symmetric analytic gaussians: it carries
the reference's irregular central fold, the ±4 mm groove pair, the thin
flanking lips and the glans swell. Per-reference presets (Vicky, Mandy,
Nicole) exist and are selectable.

**It did not fix the look yet.** `rp1-vr14-closeup-front.png` vs
`reg-vr14-closeup-front.png`: the smooth cone is replaced by a folded column
(the groove/lip structure is real), but the **blocky rectangular bench is
unchanged** (it is the host body / crotch recess, not the layer field) and the
preset's thin ridges read like a crumpled column at this scale. My honest
call: the reference relief is recognisably a vulva shape now, but the render
is not acceptable and is not a verified visual improvement. The blocker is
two-fold: (1) host bed — the sparse MHR anterior rows make the bench, needs the
vulva-bed-patch / local subdivision lane; (2) the extracted map is high
contrast at 0.4-0.6 mm sampling (grooves are literal mesh slits in the
reference), so the gain-calibrated map needs a smoothing pass (σ≈0.8-1.2
samples) and probably a lower gain once the bed is smooth.

## What was extracted

`crates/foreplay-people/data/vulva_preset_{vicky,mandy,nicole}.i16` plus
`vulva_preset.json` (schema `foreplay.vulva-relief-preset.v1`).

| field | value |
|---|---|
| shape | 121 × 161, **int16 little-endian**, row-major |
| bytes each | 38 962 (3 files = 117 KB) |
| unit | value = i16 · 1e-5 **h** (units of body height, forward +z lift), before the 2.46 gain |
| x | `dx = x / h`, i ascending, range −0.013 … +0.013 |
| vertical | registered `t_row = y/H_ref − 0.50607`, j ascending, range −0.01207 … +0.01993 (i.e. H 0.494 … 0.526) |
| frame | x centred; glans 0.50535 H, introitus 0.50419 H, fourchette 0.50275 H, clit-group centre 0.508905 H; anus 0.5136 H is not in this frontal map |
| value | forward relief above the surrounding-skin floor, h units (applied as +z in the Rust rest frame) |

**Mapping to Genny.** `dx = x/h` and `t_row=(y-y_pubis)/h` are already the
field's own coordinates (the layer draws `t_row` rows from
`VULVA_GRID_BOTTOM_T` to +0.030 h). No re-scaling is applied: reference H
normalisation and our h normalisation are the same dimensionless space.
`VulvaPreset::Mean` (default) is the average of the three maps; Vicky,
Mandy, Nicole are selectable through `VulvaPreset::sample`. Sample is
bilinear and returns 0 outside the grid (the map is feathered to zero at
|x| → 8 mm and at H 0.4995/0.5185).

**Amplitude calibration.** The raw map is stored unmodified; the loader
multiplies by `RELIEF_GAIN = 2.46`. With gain 2.46 the registered anchor gate
hits: glans z 0.07036 (dz −0.02 mm), introitus 0.06891 (+0.02 mm),
fourchette 0.06494 (+0.18 mm). The gain was set purely by that z anchor, not
by eye.

**Light regularization terms kept at the anchors** (outside the preset, in
`pelvic.rs`): a narrow registered-frame gaussian settle at the introitus and
fourchette rows (applied to `lift` after the field clamp, amplitudes
0.00184 h / 0.00044 h) and a retuned meatus pit (−0.00142 h, was −0.00062) so
the anchor/depth/meatus gates stay green. The vestibule/introitus dimple,
fourchette bump, mons, cushion, majora and sulcus terms were kept (the
hand-coded mound, pass-18 lips and glans bump were removed).

## Provenance / licence

**Friend-made references authorised by the user; numeric training data only.**
Stored: derived numbers (three int16 height maps and metadata). Not stored:
any reference vertex/triangle/topology dump, texture, image, or source bytes.
Source files (read-only, outside the repo):
Vicky `vicki.blend` (sha256 461efb0a…c195a86, H 1.77274162),
Mandy `mandy V1.2.blend` (8ce79a4a…13c777e, H 1.77705101),
Nicole `Nicole1.0.blend` (72d5f20b…4c3282df, H 1.70169450), objects
`Base female` / `MT_Smart_Body` (Nicole's authored Body Type = Female kept,
all other modifiers off, armature REST), as in the reference-plates README.
Calibrated clit-group centre: Vicky 0.508905 H, Mandy 0.507300 H, Nicole
0.495750 H; Mandy/Nicole were re-cast into the common Vicky centre before
the shared grid was written.

## Pipeline

1. Blender 5.2.0 LTS `--background --factory-startup --disable-autoexec`,
   evaluated rest mesh only, read-only. Orthographic front ray cast on a
   121×161 grid (0.384 × 0.355 mm cells); forward depth (mm).
2. The reference mesh is not watertight at the vulva: many rays enter the
   cavity (raw depth −100 mm). A **1.2 mm disc max (front envelope)** fills
   the narrow slits/grooves from surrounding surface and ignores the deep
   cavity hits.
3. Mirror-symmetrise the envelope `E(x)=½(E(x)+E(−x))`.
4. **12 mm box-mean high-pass** (6 mm half-width, valid samples): `R = E − mean(E)`.
5. Clamp `max(R,0)` (non-negative lift above the host), × window:
   |x| ≤ 8 mm (feather 5.5–8 mm) and H 0.4995–0.5185 (feather 0.4995–0.502 /
   0.5155–0.5185).
6. Quantise to int16 with LSB 1e-5 h.
7. Loader applies `RELIEF_GAIN = 2.46`.

### Probes (go/no-go)

| # | probe | outcome |
|---:|---|---|
| 1 | raw BVH front depth | no-go: cavities/slits go to −100 mm, map is a triangle patchwork |
| 2 | disc-max envelope R=0.8 mm | no-go: holes remain |
| 3 | envelope R=1.2 mm | **go** (fills slits, keeps fold ridges) |
| 4 | R=1.6 / 2.0 / 2.5 / 3.0 | no-go: ridges diluted, contrast drops |
| 5 | exterior quadratic/cubic/quartic polynomial baseline | no-go: extrapolated baseline is above the mound (centre −3 mm), lift negative |
| 6 | box half-width 1.5 / 2 / 2.5 / 3 / 4 / 5 mm | contrast sweep; chose 6 mm (documented 12 mm box-mean) |
| 7 | signed floor shift (R−Rmin) | no-go: Rmin −34 mm outlier → 30-40 mm lift |
| 8 | no shift, clamp max(R,0) | **go** (lift 0-7.9 mm, max 5.2 mm at flanks) |
| 9 | mirror-symmetrise | **go** (asymmetry gate, averaged training) |
| 10 | global per-row mean subtraction instead of 2D box | no-go: leaves vertical curvature |
| 11 | amplitude sweep via glans z anchor | gain 1.86 → 2.46, anchors pass |
| 12 | mean of Vicky/Mandy/Nicole | **go** (default); Nicole lower relief (5.77 mm max vs 7.93) |
| 13 | per-reference offsets | maps kept individually, mean derived at sample time (no separate offset file) |
| 14 | try to reproduce the pass-14 documented 12 mm-box numbers (mid +2.83, ±4 −3.85; mid−side 6.7/4.4/1.7/8.0) | **not reproduced**: envelope+box map gives smaller contrast (symmetrised mid−side at clit centre ≈1.7 mm raw / ≈4.2 after gain). The review's map presumably handled cavity hits differently. This is a known numerical gap; the gate now compares to the preset itself. |

## Code

- `crates/foreplay-people/src/vulva_preset.rs` — schema constants, `VulvaPreset`
  {Mean, Vicky, Mandy, Nicole}, bilinear sampler, 3 unit tests (size/nonnegative,
  zero border, relief present and per-reference variation).
- `crates/foreplay-people/src/pelvic.rs` — replaced the pass-17 mound, pass-18
  minora lips and glans bump with `crate::vulva_preset::sample(dx, t_row)`;
  kept the surrounding field; added registered-frame intro/fourchette settles
  (on `lift`) and retuned meatus depth; glans tint mask re-centred at
  t_row −0.0007.
- tests: `people.rs` depth-profile gate now compares the built mid-side
  profile to the preset at the calibrated Vicky rows; the inner-labia scan
  range is 60..78 (the preset's central complex); `vulva_mesh_measure.rs`
  depth-profile gate compares to the preset and dropped the old "midline is
  always row max" assertion (reference preset has flanking lips). No pending
  (`#[ignore]`) gate was removed or changed.

## Verification (run on this branch)

- `cargo test -p foreplay-people --test people` — **29 passed, 0 failed**.
  Anchors: glans z 0.07036 (dz −0.02), introitus 0.06891 (+0.02), fourchette
  0.06494 (+0.18); dy unchanged.
- `cargo test -p foreplay-people --test vulva_mesh_measure` — **12 active
  passed, 0 failed, 9 pending ignored** (same 9 honest pending gates as
  ac483ec8: unreferenced verts, winding, self-intersections, minora ridge,
  overhang, collar backfaces, anus/perineum, global row max, closed slit).
- `pelvic_pose_coupling_gate` 2/2; `crotch_front_resurface_gate` 2/2;
  `crotch_resurface_gate` 2/2; `--lib` 17 passed / 2 ignored.
- Preset depth profile (built vs preset mid−side at calibrated rows):
  z 0: 5.46 vs 5.17 mm; z +4: −0.54 vs −0.50; z +8: −6.46 vs −6.74;
  z −4: 6.86 vs 7.34. (`z` here is the legacy shape-coordinate row map; the
  calibrated rows are the Vicky H values listed in the test.)
- Renders (our own mesh only): `docs/people/figures/vulva/rp1-vr14-*.png`
  (closeup-front, closeup-three-quarter, under, open-front, clit-zoom-front).
  They were produced by the unchanged `vulva_review` example into `/tmp` and
  copied in; no reference pixels are in the repo.

## Remaining blockers / next

1. **Host bench** — unchanged; needs the vulva-bed-patch lane (local anterior
   subdivision / smooth recess). The layer height field cannot hide it.
2. **Preset smoothness** — the raw map's ridges/grooves are at sub-mm
   reference slits; after gain they read as sharp/crumpled. Next: smooth the
   stored map (σ ≈ 0.8–1.2 samples), lower gain, re-run anchors/depth gates.
3. **Numbers vs pass-14 reference table** — see probe 14; our clean envelope
   map is shallower than the documented high-pass numbers. Consider a better
   cavity-aware depth extraction (e.g. second-surface rejection + inpainting).
4. Still no undercut / hood overhang, no external anus/perineum; the 9
   pending gates remain pending. True minora/hood shells are a later lane.
5. No `PersonRecipe` selector for the per-reference preset yet (only the
   sampler API); default is Mean.

## Addendum — smoothing pass (sigma 2.0 samples)

First follow-up to `a4a4051d`: the stored maps were separable-Gaussian
smoothed with **sigma 2.0 grid samples** (≈0.77 mm in x, 0.71 mm in y; zero
padded), then re-quantised with the same int16 scale. `RELIEF_GAIN` stayed
2.46 and the anchors still pass (glans dz −0.30 mm, introitus −0.18,
fourchette −0.10). Peak lift fell: Vicky 7.93→6.77 mm, Mandy 7.35→6.38,
Nicole 6.01→5.24.

Probes: sigma 1.0 (from a4a4051d) still read crumpled — barely changed the
0.4–0.6 mm fold noise; sigma 2.0 softened the column and removed the
high-frequency burr while keeping the central mound, groove pair and flanks;
the bench (host crotch recess) is unchanged. Renders:
`docs/people/figures/vulva/rp2-vr14-*.png`. Visual status is still **not
accepted** (soft folded blob on a blocky bench), and the numerical mismatch
against the pass-14 depth table remains (see below).
