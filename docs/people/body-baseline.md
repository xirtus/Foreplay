# Body baseline — six reference fits with the 20 scan components

> **Superseded for the committed presets, 2026-12-23.** The presets were refitted on the
> new sculpted body (`sculpt=1`, `measured=1`, BodyDetail controls) and each has a
> `NAME.fpwrap` dense numeric wrap now. Current gate numbers, per-view IoU and surface
> distances: [body-wrap-baseline.md](body-wrap-baseline.md). The tables below are the
> previous pre-wrap scan/slider-only run and remain as history.

Current-fitter baseline on `codex/genny-body-shape` at `e0d3b427`
(`origin/codex/genny-anatomy-integrated`, fast-forwarded).  It supersedes the
historical 48-slice Vicky/Mandy checks: those measured with the older
torso-girth `Profile` and their committed `.fpbody` files had **no `scan`
line** (slider-only).  This page is the first current-fitter reference baseline
and the source of the scan-bearing presets in [`presets/`](presets/). Rendered
nude Genny body views of all six presets (full body + chest / pelvis / rear
close-ups, with the baseline IoUs repeated): [`reference-body-views.html`](reference-body-views.html).

**Verdicts in one line**

- Vicky, Mandy, Nicole, Jason, James, Halloween are all fitted to a useful
  silhouette with the full current probe, but **none is an exact match**.
  Overall corrected RMS: 2.28, 2.64, 2.16, 2.71, 1.96, 1.30 cm.
- Matching scanned bodies adds real accuracy over the old slider-only presets
  (Vicky 2.63 -> 2.28 cm; Mandy 2.92 -> 2.64 cm on the same current probe).
- The old presets still rebuild a Person (slider-only fallback), but they do not
  carry the 20 MHR scan components; the gallery should use these six.
- All six presets reload through `BodyPreset::from_text(...).person(1)` and
  build the Genny anatomy (222 bones, 86 muscle groups, 1096 tets, 1368 skin
  vertices); no anatomy or pose error.

Fitted faces on these six presets: [reference-face-fits.md](reference-face-fits.md).

## Sources and clean nude-body extraction

All work happened outside the repo in
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/reference-baseline/`.
Reference files were opened read-only; nothing was saved back.  No mesh bytes
are in the repo — only the numeric `.fpbody` presets.

Blender 5.2.0 LTS (`-b --factory-startup --disable-autoexec`) exported only the
named body object(s), with every modifier disabled (rest pose; stored shape
keys still active) and world-space vertices taken from the evaluated
depsgraph.  A triangle is excluded when its worst vertex has **genital vertex
group weight >= 0.5** (the rule the reference-form metrology uses, e.g.
`Genitals`, `Anus`, `Labia_Minora_*`, `Clitoris`, and for the other references
`shaft`, `testicl`, `glans`, `foreskin`, `vagina`, `rectum`, ...).  Vertices
left unused are dropped.  Arms, hands, legs, head and all non-genital body
stay.  This is a fitter-input cleanup only; it does not alter the references.

| ref | source (SHA-256 prefix) | body object(s) | raw verts / tris | genital-group names | genital-weighted tris dropped | kept verts / tris |
|---|---|---|---:|---:|---:|---:|
| vicky | `vicki.blend` (`461efb0a…`) | `Base female` | 17,801 / 35,554 | 13 | 3,560 | 16,013 / 31,994 |
| mandy | `mandy-body-fit/mandy-body.obj` (`b8cfef20…`) + mask from `mandy V1.2.blend` | `Base female` topology | 17,801 / 35,554 | 13 | 3,560 | 16,013 / 31,994 |
| nicole | `Nicole1.0.blend` (`72d5f20b…`) | `MT_Smart_Body` | 45,594 / 91,184 | 68 | 36,110 | 27,610 / 55,074 |
| jason | `Jason_concept/Jason-concept.blend` (`0effc306…`) | `Jason Duval` | 18,484 / 36,572 | 14 | 4,124 | 16,446 / 32,448 |
| james | `James_Sunderland.blend` (`f9573da6…`) | `James Mesh` | 33,774 / 67,492 | 24 | 16,924 | 25,346 / 50,568 |
| halloween | `Halloween/Halloween.glb` (`f5762293…`) | `Body 0` + `Head 0` | 56,742 / 108,820 | 0 | 0 | 56,742 / 108,820 |

Notes / verification:

- **The saved Vicky FPM carried the base-mesh genitals.**  `vicky-nude-authored.fpm`
  (26,775 split glTF vertices, 35,554 triangles) was all of `Base female`; its
  source mesh has 3,560 genital-weighted triangles out of 35,554 (13 groups).
  Removed in the clean FPM; original untouched.
- **The Mandy OBJ also still contained the base topology's genital faces.**
  The OBJ has no vertex groups or materials; its vertex/face indices match
  `Base female` in `mandy V1.2.blend` exactly (17,801 / 17,778), and that
  mesh's 13 genital groups put 3,560 of the OBJ's 35,554 triangles at
  weight >= 0.5.  Those were removed using the blend's weights (the OBJ itself
  is otherwise the custom mesh).  The supplied OBJ's height is 177.71 cm.
  (The `mandy/dump.fpm` named in the earlier note is the old 18,439-vertex
  *fitted body*; it is not a reference and was not used.  The old reference
  dump `mandy/dump.fpm.src.fpm` has the same 17,801 vertices as the OBJ.)
- `Halloween.glb` has ten meshes but no materials.  `Body 0` (32,334 v) is the
  body and `Head 0` (24,408 v) is the skin head; `Head 1..8` (eyes, teeth,
  lashes, etc.) are excluded.  There are no vertex groups, so no genital
  excision was possible or applied; the body is MetaHuman's smooth nude body.
  Combined height 168.6 cm.  It is a GLB with node transforms none, so Blender
  import gives Z-up world coordinates directly.
- Removal counts: `Rigidity`, `Pubic`, etc. groups can cover a wide pelvis
  region in Nicole (17,982 verts at >=0.5 before compacting), which is why her
  dropped-triangle count is large; the same public metrology rule was used.
- Images, FPMs, reports and logs are external: see the `reference-baseline/`
  directory.  The `scripts/people/measure_reference_forms.py` reference list
  was the source of body-object names and hashes; no new reference was added.

## Commands

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/.worktrees/genny-body-shape
git fetch origin
git merge --ff-only origin/codex/genny-anatomy-integrated     # e0d3b427
export CARGO_TARGET_DIR=/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/target
D=/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/reference-baseline

# clean nude-body FPMs (examples; script in $D/export_clean_fpm.py)
Blender -b --factory-startup --disable-autoexec --python $D/export_clean_fpm.py -- \
  blend /Users/xmacbookm5/Projects/persona/metahuman/vicki.blend 'Base female' $D/vicky-clean.fpm
Blender ... -- blend /Users/xmacbookm5/Projects/persona/metahuman/Nicole1.0.blend 'MT_Smart_Body' $D/nicole-clean.fpm
Blender ... -- blend .../James_Sunderland.blend 'James Mesh' $D/james-clean.fpm
Blender ... -- blend .../Jason_concept/Jason-concept.blend 'Jason Duval' $D/jason-clean.fpm
Blender ... -- gltf .../Halloween/Halloween.glb 'Body 0,Head 0' $D/halloween-clean.fpm
Blender ... --python $D/mask_obj_with_blend.py -- '.../mandy V1.2.blend' .../mandy-body.obj $D/mandy-clean.fpm

# current fitter (same example that scripts/people/fit_body.py calls, fed the clean FPMs)
cargo run --release -q -p foreplay-people --example fit_body -- $D/vicky-clean.fpm   $D/vicky   --name vicky
cargo run ... -- $D/mandy-clean.fpm   $D/mandy   --name mandy
cargo run ... -- $D/nicole-clean.fpm  $D/nicole  --name nicole
cargo run ... -- $D/jason-clean.fpm   $D/jason   --name jason
cargo run ... -- $D/halloween-clean.fpm $D/halloween --name halloween
cargo run ... -- $D/james-clean.fpm   $D/james-sex-man --name james --sex man
```

`--sex`/`--height` auto except James (`--sex man`; auto gave `sex 0.50`, RMS
2.01; the male override gives 1.96 and the right sex).  Jason auto chose
`sex 1.00`.  All others auto chose `sex 0.00`.  `--fat 0.25` default.

## Results

48 -> current 64-slice outline-band probe; 20 scan components + 19 sliders;
sliders held ±4, scan ±6; the `closeness` column is the fitter's RMS of the
current corrected residuals (girth, torso girth, width, reach, 7 front + 7 back
outline columns), not the older torso-girth-only number.

| ref | sex | height m | mass kg | closeness cm | start cm | bodies / s | at limit |
|---|---:|---:|---:|---:|---:|---:|---|
| vicky | 0.000 | 1.773 | 59.8 | **2.28** | 2.71 | 257 / 10.1 | scan component 10, scan component 16, neck |
| mandy | 0.000 | 1.777 | 69.4 | **2.64** | 2.84 | 257 / 6.1 | neck |
| nicole | 0.000 | 1.702 | 59.9 | **2.16** | 2.43 | 260 / 5.3 | — |
| jason | 1.000 | 1.865 | 102.2 | **2.71** | 3.19 | 257 / 4.2 | buttock_lift |
| james | 1.000 | 1.742 | 67.2 | **1.96** | 2.32 | 221 / 3.3 | scan component 16 |
| halloween | 0.000 | 1.686 | 62.4 | **1.30** | 2.04 | 258 / 5.4 | scan component 16, neck |

Per-region gap (cm, mean absolute of the current four-reading residuals over the
region; bands: lower legs <0.30 H, thighs 0.30–0.46, hips/buttocks 0.46–0.57,
waist/belly 0.57–0.66, chest/breasts 0.66–0.80, shoulders/neck 0.80–1.0):

| ref | lower legs | thighs | hips/buttocks | waist/belly | chest/breasts | shoulders/neck |
|---|---:|---:|---:|---:|---:|---:|
| vicky | 1.33 | 1.40 | **3.94** | 0.92 | 3.17 | 1.73 |
| mandy | 1.60 | 0.63 | **4.73** | 1.10 | 3.93 | 1.31 |
| nicole | 1.34 | 0.80 | **3.50** | 0.88 | 3.31 | 1.76 |
| jason | 2.03 | 1.05 | 3.78 | 0.69 | **4.50** | 1.72 |
| james | 1.21 | 0.66 | 2.77 | 0.77 | 3.35 | 1.59 |
| halloween | 0.95 | 0.69 | 0.84 | 0.93 | 2.25 | 1.72 |

Biggest named-tape misses (model -> ours, cm; full table in each report):
vicky breast fold height % 59.7 -> 66.4, breast spacing 16.0 -> 12.0 (+4.0),
projection 2.6 -> 4.7; mandy fold 62.4 -> 66.4, spacing 17.0 -> 14.0,
cleavage 4.5 -> 2.1, projection 3.4 -> 5.8; nicole upper slope 46.1 -> 37.9,
spacing 17.0 -> 12.0, cleavage 5.5 -> 1.7; jason bust girth 98.2 -> 119.1 and
upper slope 8.2 -> 30.8 (the male chest apex is a bad match), thigh 60.0 ->
62.7; james upper slope 8.1 -> 1.5, buttock projection 2.9 -> 5.2, hip girth
91.0 -> 89.2; halloween upper slope 39.8 -> 27.8, cleavage 3.5 -> 1.0, calf
34.5 -> 33.0.  The same control-shortfall pattern remains: chest/bust (breast
spacing, cleavage, fold height), hips girth/depth, and shoulders/neck.

### Independent silhouette / 3D check

2 mm common-origin orthographic raster of the aligned, z-centred source and
fitted FPMs (same `silhouette_metrics.py` as the historical check); signed-tetra
volume on the triangle soups.  The mask includes the head; the fitter does not
fit head/face, so head differences count in the IoU.

| ref | front IoU | side IoU | front contour dist, both ways cm | side contour dist, both ways cm | volume fit / ref cm³ | height fit / ref cm |
|---|---:|---:|---|---|---|---|
| vicky | 0.827 | 0.853 | 1.43 / 1.17 | 1.12 / 1.12 | 58,070.6 / 58,285.0 | 176.09 / 177.27 |
| mandy | 0.829 | 0.859 | 1.52 / 1.26 | 1.16 / 1.15 | 67,065.4 / 68,140.8 | 176.48 / 177.71 |
| nicole | 0.852 | 0.877 | 1.15 / 1.01 | 0.96 / 0.95 | 57,909.4 / 56,916.4 | 170.22 / 170.17 |
| jason | 0.894 | 0.885 | 1.09 / 0.89 | 1.08 / 1.08 | 98,419.4 / 97,698.9 | 185.51 / 186.47 |
| james | 0.908 | 0.907 | 0.77 / 0.65 | 0.75 / 0.73 | 64,966.3 / 63,350.7 | 174.26 / 174.20 |
| halloween | 0.919 | 0.820 | 0.59 / 0.59 | 2.23 / 1.22 | 59,484.8 / 57,503.4 | 168.47 / 168.60 |

Caveats: volume is the signed-tetrahedron sum and the source meshes are open
where the genital triangles were removed (or where hands separate), so the
absolute value is an origin-dependent proxy; use the silhouette columns as the
primary independent check.  Silhouette areas and x-bounds are in
`reference-baseline/<ref>/silhouette.txt` (e.g. Vicky front area 4,998 vs 4,848
cm², x bound ±63.77 vs ±61.59; Halloween side IoU is low chiefly from the
unfitted, high-detail head/nose in the reference mask).  These are single-body
checks, not a population sample.

### Slider positions / pinned values

Full lists are in each report and in `presets/<name>.fpbody`.  Only these are
at a limit: Vicky scan 10, scan 16, neck; Mandy neck; James scan 16; Jason
buttock_lift (+4.00); Halloween scan 16, neck.  Nicole has none at limit.
The scan components that pin are at ±6.0; other large sliders include Vicky
shoulder_width −3.72; full lists are in the reports and presets.  Having body
shape from the 20 scan components did not remove the old chest/hip control gaps.

## Scan vs no-scan (old slider-only presets)

The two previously committed presets at `240ea851` had no `scan` line.  They
were re-measured here with the current `Profile`, the clean target and the
fitter's pose probe, so they compare to the new scan fits on the same number.
They are **not** the historical published 2.15 / 2.33 cm values, which used the
older 48-slice torso-girth probe and are kept in
[vicky-fit-check.md](vicky-fit-check.md) / [mandy-fit-check.md](mandy-fit-check.md)
as history.  (Old metric, recorded: Vicky 2.15, Mandy 2.33; these used a
different target without the genital excision.)

| ref | old no-scan closeness cm | new scan closeness cm | old gaps (legs/thighs/hips/waist/chest/shoulders) | new gaps |
|---|---:|---:|---|---|
| vicky | 2.630 | **2.279** | 1.33 / 1.58 / 4.89 / 1.37 / 3.42 / 1.94 | 1.33 / 1.40 / 3.94 / 0.92 / 3.17 / 1.73 |
| mandy | 2.922 | **2.643** | 1.60 / 0.99 / 5.25 / 1.71 / 4.27 / 1.61 | 1.60 / 0.63 / 4.73 / 1.10 / 3.93 / 1.31 |

So the 20 scan components buy 0.35 cm (13%) on Vicky and 0.28 cm (10%) on
Mandy, mostly in waist, hips and thighs, while `hips/buttocks` remains the
worst band in both (4–5 cm).

## Validation

For each committed `docs/people/presets/<name>.fpbody`:
`BodyPreset::from_text(read_to_string)` -> `preset.scan` is `Some` with 20
components -> `preset.person(1)` succeeds.  A temporary Rust check printed for
all six: scan `some(20)`, the same RMS as its fit report, and the anatomy
header **222 bones, 86 muscle groups, 3612 muscle vertices, 1096 tets, 1368 skin
vertices, 2608 skin triangles**.  The same check loaded the old no-scan
presets (`scan none`) and still built a Person (slider-only fallback).  Fit
candidate bodies during the runs also all built through `Person::new`.
No frame/UI/anatomy test beyond construction was run; anatomy-vs-reference
internal anatomy was not compared.

Validation output is in the external
`reference-baseline/<ref>/docs-preset-eval.txt` files.  Committed-only check:
the presets are plain numbers; no mesh, texture or weights are in the repo.

## Files

- Presets (all 20-component scan): [vicky](presets/vicky.fpbody), [mandy](presets/mandy.fpbody),
  [nicole](presets/nicole.fpbody), [jason](presets/jason.fpbody),
  [james](presets/james.fpbody), [halloween](presets/halloween.fpbody).
- External per-reference outputs: `/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/reference-baseline/<ref>/`
  (`<ref>-report.txt`, `.json`, `-compare.png`, `.fpbody`, `run.log`,
  `preset-eval.txt`, `fitted.fpm`, `silhouette.txt`) and the clean FPMs at the
  directory root.  Cleaning helpers: `export_clean_fpm.py`,
  `mask_obj_with_blend.py`.  These stay outside the repo.
- Historical clean-up state: the old slider-only presets are at commit
  `240ea851`; the old fit-check docs are explicitly historical and their
  measured values are recorded in this page's scan/no-scan table.
