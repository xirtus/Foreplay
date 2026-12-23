# Vicky nude body: end-to-end fit check

> Historical revision note: this check ran on the integrated `d320549f` base with the torso-girth
> correction. After the later master merge, `body_fit.rs` uses the newer outline-band `Profile`
> (`a2d1dc9b`); these exact numbers have not been recomputed on that newer fitter.
>
> Illustrated summary: [reference-body-measurements.html](reference-body-measurements.html#fits).
>
> Current scan-bearing baseline (64-slice probe, 20 scan components, clean body): [body-baseline.md](body-baseline.md). The preset files were replaced there; these tables remain historical.

A measured test of `scripts/people/fit_body.py` on the local Vicky reference, on
branch `codex/genny-body-shape` (from `origin/master` at `d320549f`).  Only
derived numbers are committed.  No reference mesh, weights, textures or images
are in the repo; the Vicky file and all temporary exports live outside it in
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/`.

## Verdict

**Not accurate as an anatomical match; a usable, measured silhouette fit.**

The master fitter (before this branch's change) reports 2.15 cm average tape
difference on Vicky.  After the fitting-measurement correction in this branch it
reports 2.33 cm on its own (corrected) measure; the *same corrected measure*
scores the old fit at 3.04 cm.  Independent silhouette comparison agrees that
the new fit is a little closer:

| independent check (2 mm raster) | master fit | this branch | reference |
|---|---:|---:|---:|
| front silhouette IoU | 0.790 | **0.817** | 1 |
| side silhouette IoU | 0.834 | 0.833 | 1 |
| front mean contour distance, both directions (cm) | 1.57 / 1.49 | **1.47 / 1.26** | 0 |
| side mean contour distance, both directions (cm) | 1.28 / 1.28 | 1.29 / 1.28 | 0 |
| volume, cm³ | 57,577 | **57,363** | 56,763 |
| surface area, cm² | 16,946 | 16,457 | 17,229 |
| left-right bounds, cm | ±66.18 | **±64.01** | ±61.59 |
| height, cm | 176.10 | 176.11 | 177.27 |
| front-back bounds, cm | −14.87 .. 14.59 | −14.88 .. 14.68 | −14.46 .. 10.85 |

This is **not** accurate enough to call a match.  The fit is several centimetres
out on named tapes (hips +4.1 cm, chest/bust +2.1 cm, bust depth −2.1 cm, seat
depth +1.9 cm, calf −1.5 cm), has front-silhouette IoU 0.82 at best, and the
shoulders/neck and chest bands still average above 1 cm error.  Three sliders
sit at the ±3.0 fitting limit.  What is needed is listed under
[What still limits it](#what-still-limits-it).

## Reference and nude-body isolation

`~/Scans` is **missing on this host** (`test -e ~/Scans` is false), so the
`python3 scripts/people/fit_body.py ~/Scans/` form could not be run and no scan
fixtures were invented.  The one Vicky reference was used instead:

- Reference: `/Users/xmacbookm5/Projects/persona/metahuman/vicki.blend`
  (744,555,608 bytes, SHA-256 `461efb0a…d195a86`).  Licence status was not
  established locally: keep it out of the repo; this check stores only numbers.
- Blender 5.2.0 LTS, always `-b --factory-startup --disable-autoexec`; the
  `.blend` was opened read-only (never saved).
- `Base female` is mesh `Ashley_Williams`: 17,801 vertices, 17,778 polygons,
  parent `Female Rig` (387 bones).  The scene also contains `tanktop`,
  `Shortsjeans`, `brabikini`, `gstringbikini`, `Body_Military_Fatigues`,
  `Shoe.L/R`, `Glasses_01`, `scalp`, `brows`, `eyelashes`, `necklace`,
  `bracelet(s)`, `piercings`, `PC_020_A_AGT_HEAD_003`, lights, camera and
  `Bone_Shapes`; all were excluded.  `Base_Eyes` and `Base_Teeth` were excluded
  too (use the skin body only).

The export is the tiny external helper
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/export_body_only.py`:

1. assert `Base female` is the 17,801-vertex mesh and `Female Rig` has 387 bones;
2. set the rig's `pose_position = "REST"` (no saved pose applied);
3. disable **every** viewport/render modifier on the body, including the
   `Mask` modifier that otherwise removes 2,917 vertices under the clothes and
   the Subdivision/CorrectiveSmooth/displace modifiers;
4. leave this file's saved body shape keys at their authored values (the
   important non-zero ones include `Base_Body_Shape` 1.0, `vicki new shape` 1.0,
   `Key 556` 1.0, `PBMGensShape_01` 1.0, `Torso - Navel Depth (BAB)` 1.0,
   `Mouth_Corner_Fix` 0.7; the rest are mostly tiny finger/face keys);
5. evaluate the depsgraph, make a new mesh from the result, clear its material
   slots, select **only** that object, and export a GLB with
   `export_apply=True, export_animations=False, export_materials='NONE',
   export_skins=False, export_morph=False, export_cameras=False,
   export_lights=False, export_extras=False`.

Result (GLB parsed directly):

- 1 node, 1 mesh, 1 primitive, 17,801 vertices, 35,554 triangles;
- 0 materials, 0 images, 0 textures, 0 skins, 0 animations, 0 cameras;
- bounds after export (Blender metres): x ±0.6159, y −0.1321..0.1210,
  z 0.0133..1.7860; after `fit_body` align: height 1.7727 m, up `+Y`, facing
  `+Z`, 1 unit/m.
- SHA-256 of the temp GLB: `d8698e53…8bf92585`.

**Authored keys vs pure Basis.** A second export with every shape key zeroed
(17,801 vertices, height 1.8003 m, x ±0.6308) was fitted for comparison: with
the old measure it scored **2.77 cm vs 2.15 cm** for the authored body.  The
authored shape keys are Vicky's actual shape; pure Basis is not used below.
Both temporary files are outside the repo.

Re-export:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec \
  /Users/xmacbookm5/Projects/persona/metahuman/vicki.blend \
  --python /Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/export_body_only.py -- \
  /Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/vicky-nude-authored.glb authored
```

## Exact fit command

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/.worktrees/genny-body-shape
export CARGO_TARGET_DIR=/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/target

python3 scripts/people/fit_body.py \
  /Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/vicky-nude-authored.glb \
  --yes --no-open --name vicky \
  --out /Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/final
```

`--sex` and `--height` were left to the fitter (auto).  The baseline run used
the same command on unmodified master, with `--name vicky-authored` and
`--out .../vicky/runs/baseline-auto`.

- Master: 2.15 cm (start 2.42), 131 bodies, 6.0 s; sex 0.183, height 1.773 m,
  mass 57.6 kg, body fat 0.25.
- This branch: 2.33 cm (start 3.43) on the corrected measure, 89 bodies, 4.0 s;
  sex 0.184, height 1.773 m, mass 58.7 kg, body fat 0.25.
- Both: pose from the model = arms 47° below level, legs 14° apart; 48 slices
  from 0.04 H to 0.86 H; 19 `BodyShape` sliders held to ±3.0.

Outputs: [`final/vicky-report.txt`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/final/vicky-report.txt>),
[`final/vicky-compare.png`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/final/vicky-compare.png>),
[`final/vicky.fpbody`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/final/vicky.fpbody>);
the committed numbers-only copy is [`docs/people/presets/vicky.fpbody`](presets/vicky.fpbody).
Baseline pictures/report: [`baseline-auto/vicky-authored-compare.png`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/baseline-auto/vicky-authored-compare.png>),
[`baseline-auto/vicky-authored-report.txt`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/runs/baseline-auto/vicky-authored-report.txt>).

## Per-region fit error

Mean absolute four-reading difference in cm per region (half the girth
difference, front difference, back difference, half the side-reach difference;
the same readings `Profile::residuals` uses, averaged over that band's slices).
Bands: lower legs < 0.29 H, thighs 0.29–0.47, hips/buttocks 0.47–0.56,
waist/belly 0.56–0.66, chest/breasts 0.66–0.76, shoulders/neck ≥ 0.76.

| region | master fit, old summed-girth measure | master fit, torso-girth measure | this branch, torso-girth measure |
|---|---:|---:|---:|
| lower legs | 1.20 | 1.20 | 1.21 |
| thighs | 1.29 | 1.29 | 1.38 |
| hips/buttocks | 1.79 | 1.57 | **1.18** |
| waist/belly | 1.36 | 1.37 | **0.99** |
| chest/breasts | 1.65 | 2.96 | **2.04** |
| shoulders/neck | 1.67 | 1.78 | **1.69** |
| **overall RMS (all four readings)** | **2.15** | **3.04** | **2.33** |

The middle column is the master-fitted body measured with this branch's
corrected probe; the last column is this branch's refit.  Both fits are also
comparable under the old probe: master 2.15, this branch 2.78 overall.  So the
rebalance is real, not a universal win: the torso (chest, waist, hips) is
better, the old summed-girth score and the thighs are slightly worse.  Under
the corrected measure the chest band is still 2.04 cm (driven by arms merging
into the torso cut) and shoulders/neck 1.69 cm.

Named tapes printed by the report (cm):

| tape | Vicky | master fit | this branch |
|---|---:|---:|---:|
| height | 177.3 | 176.1 | 176.1 |
| chest / bust | 72.6 | 68.9 | 74.7 |
| waist | 61.5 | 59.7 | 61.6 |
| hips | 101.4 | 103.2 | 105.5 |
| thigh | 52.8 | 53.3 | 54.1 |
| calf | 38.0 | 36.5 | 36.5 |
| bust depth | 24.4 | 24.3 | 22.3 |
| seat depth | 20.4 | 22.1 | 22.3 |

Largest remaining per-slice residuals in the new fit (corrected measure, cm):

| slice height | band | reading |
|---:|---|---|
| 0.738 H | chest/breasts | torso girth 90.3 → 128.4 (arms have merged with the torso in our body's cut; +19.1 half-diff) |
| 0.755 H | chest/breasts | 93.8 → 116.9 (+11.6) |
| 0.773 H | shoulders/neck | 89.0 → 107.4 (+9.2) |
| 0.494 H | hips/buttocks | 118.8 → 104.8 (−7.0; Vicky's two thighs are still separate here, ours have merged) |
| 0.337 H | thighs | front +3.82, back −5.46 (front/back placement of the mid-thigh) |
| 0.040 H | lower legs | front +3.77, back +2.84 (ankle/foot blend) |
| 0.860 H | shoulders/neck | torso girth 30.7 → 36.6; front +3.22 (neck base) |

These very large girth numbers at 0.738–0.773 and 0.494 H are **topology
transitions** (whether arms stay separate from the torso, whether the thighs are
still apart) and not smooth shape error.  They are the main reason a single
"closeness" number is misleading; the independent silhouette/volume numbers
above are the check.

## Slider values

Standard deviations among adults; `*` = pinned at the fitter's ±3.0 limit.

| slider | master | this branch |
|---|---:|---:|
| shoulder_width | −1.55 | −3.00* |
| shoulder_slope | −1.32 | −0.62 |
| neck | −3.00* | −3.00* |
| ribcage | +0.54 | +0.57 |
| back | −3.00* | +0.92 |
| chest | +1.79 | −0.11 |
| bust | +1.66 | +1.14 |
| bust_lift | +1.71 | +0.18 |
| waist | +0.24 | +0.45 |
| belly | +0.94 | +0.97 |
| hips | +0.50 | +0.89 |
| buttocks | −0.29 | −1.25 |
| buttock_lift | +0.60 | −0.67 |
| thighs | +0.32 | +0.36 |
| calves | +1.54 | +1.44 |
| upper_arms | +0.13 | −3.00* |
| forearms | +0.49 | −1.78 |
| leg_length | +0.13 | −0.06 |
| arm_length | −0.09 | −0.65 |

The new fit wants narrower shoulders/upper arms, a narrower neck, less back,
less chest, more bust only modestly, larger hips, much smaller buttocks/lift,
and shorter arms.  It is not a small perturbation of the master fit: the
measurement change moves the optimum and uses three limits.  That is evidence
that these control directions are not enough for this body, not that the
sliders are "correct".

## What changed in the fitter

`crates/foreplay-people/src/body_fit.rs`:

- Added `Profile::core_girth`: the girth of the cut pieces that cross the middle
  line (the torso above the crotch; both legs where the cut has no middle piece).
  Arms and hands hanging beside the torso in an A-pose are separate pieces and
  no longer add to the torso's girth.
- `Profile::residuals` now compares `core_girth` instead of the sum of all cut
  pieces.  `Profile::girth` (the sum) is still kept and still drives the named
  tapes.
- Added `REGION_BANDS` and `Profile::region_errors_cm`: the six-band mean
  absolute tape difference printed in the report after "by region".
- Added tests `core_girth_leaves_out_an_arm_beside_the_torso` and
  `region_bands_cover_every_slice`; the existing ignored known-slider test still
  passes.
- `crates/foreplay-people/examples/fit_body.rs`: prints the per-region table.

Why: with the old sum-girth probe Vicky's fitted torso was up to ~3 cm narrow
at the chest and the arms' girth hid it (two arms added their perimeters to the
same reading).  After the change, the corrected-measure fit closes chest,
waist and hips considerably, the front silhouette improves a little, volume
error goes from +1.43% to +1.06%, and the left-right bound overshoot halves
(4.59 → 2.42 cm half-span).  Costs: the old summed-girth score is worse
(2.15 → 2.78), thighs slightly worse, front-back depth 3.74 → 3.83 cm too deep,
and surface area error grows.  This is an additive probe change, not new chest
or shoulder controls; the WIP chest branch was not read into or merged.

## Experiments tried (go / no-go)

All on the authored Vicky GLB unless noted; "old RMS" is the master 4-reading
measure (2.15 base), "new RMS" is the torso-girth measure after the change.
Silhouette numbers are the 2 mm front/side IoU above.

| # | experiment | result | go? |
|---:|---|---|---|
| 1 | auto sex | 0.183, old RMS 2.149 | baseline |
| 2 | `--sex woman` | 0.00, old RMS 2.192 | no |
| 3 | `--sex 0.25` / 0.35 / 0.5 / 0.75 | best 2.144 at 0.25 | negligible/no |
| 4 | `--height` 1.780 / 1.786 / 1.790 / 1.800 | 2.186 / 2.198 / 2.174 / 2.236 | no |
| 5 | `--rounds 12` (audit example) | 2.143 | no |
| 6 | slider limit 3 → 4 | 2.167, neck −3.18 | no |
| 7 | prior 0.6 → 0.3 (with limit 4) | 2.152, neck/back −4.0 | no |
| 8 | pose: search arm swing + elbow on top of drop | old RMS 2.149 → 1.947, **but side-view arms swing 20–30° behind the body** (compare picture visibly wrong) — rejected as metric gaming | no |
| 9 | same, with arm-depth residual added to stop the gaming | pose returns to 0; old RMS 2.18 | no |
| 10 | drop cut pieces smaller than 12 cm girth (fingers) | torso bands improve, but front IoU 0.790 → 0.777 and span worsens | no |
| 11 | ignore girth+reach where piece count differs | all-piece RMS 2.15 → 2.40, regions worse | no |
| 12 | slider reach residual weight 0.5 → 1.0 | front IoU 0.790 → 0.817, side 0.834 → 0.837, but old RMS 2.15 → 2.26; under reach-1 measure 2.432 → 2.417 | no (same trade-off, less clear) |
| 13 | girth weight 0.5 → 0.6 / 0.7 | old RMS 2.121 / 2.124; silhouette front 0.784 / 0.785, side 0.837 / 0.836 | no (mixed/marginal) |
| 14 | core girth + reach weight 1.0 | front IoU 0.819, side 0.831, old RMS 2.27 | no |
| 15 | add core-girth block *alongside* sum-girth | front IoU 0.814, side 0.836, but volume 58,807 (over by 3.6%) | no |
| 16 | pure Basis shape keys (no authored keys) | old RMS 2.765, height 1.800 m | no |
| 17 | **core girth replaces sum girth in `residuals`** | corrected RMS 3.04 → 2.33; front IoU 0.790 → 0.817; volume error 814 → 600 cm³ | **yes** |

`--fat` only changes density/mass, not the shape, so it was left at 0.25.

## With the Genny anatomy

There is no separate `with anatomy` switch in this fitter: `Person::new` always
builds the Genny skeleton, muscles, tissue cage and the `Person.anatomy`
`AnatomyAsset`; every candidate body built by `fit` (`body_mesh`) goes through
that path.  A separate check loaded the committed preset and built a Person:

```
preset vicky: sex 0.184, height 1.773 m, mass 58.7 kg, body fat 0.250
anatomy header: 222 bones, 86 muscle groups, 3612 muscle vertices, 1096 tets,
               1368 skin vertices, 2608 skin triangles
pose(rest): 18,439 vertices, 36,874 triangles
```

No anatomy construction or pose failure and no additional constraint appeared;
all 89 anatomy-backed bodies in the final fit built.  This does **not** test
tissue solving, anatomy-vs-reference organs, or pelvic anatomy parity — static
tape fit proves nothing about the pelvic layer.  (The anatomy counts are from
this preset; the reference's own internal anatomy is not available in the
.blend and was not compared.)

## What still limits it

- **Shoulders / neck / upper arms.** `shoulder_width`, `neck` and `upper_arms`
  are all at −3.0 SD; the neck base is still too wide behind (+1.5 cm at 0.773 H)
  and front (+3.2 cm at 0.86 H) and the shoulder line sits differently.  A nape
  / neck-root and shoulder-girdle control (or the WIP chest/shoulder work) is
  the missing dimension.  The master already had `neck` and `back` at -3.0.
- **Chest / breast shape.** With the corrected measure the chest band is
  2.04 cm (still the worst band): bust depth is 2.1 cm short while chest/bust
  girth overshoots 2.1 cm.  The tape is a convex-hull profile only: it has no
  left/right breast-apex probes, no cleavage or spacing reading, and no surface
  map, so it cannot resolve projection vs. width.  The chest band also contains
  the 0.738–0.773 H arm/torso merge transitions (huge listed residuals).  This
  needs the breast metrology work, not another global slider.
- **Hips / buttocks / thighs.** Hips girth +4.1 cm and seat depth +1.9 cm too
  much, although the corrected band error dropped.  The 0.494 H thighs-merge
  transition (Vicky separate, ours merged) is −7.0 cm (half-girth).  Front/back
  mid-thigh at 0.337 H is +3.8 / −5.5 cm.  A crotch-height / thigh-gap / glute
  shape control is missing.
- **Ankles/feet** (0.04 H): front +3.8 cm, back +2.8 cm; shape of the ankle
  blend, not a named control.  **Calf** is 1.5 cm narrow.
- **Arms** are matched only in side reach and summed girth; the pose is just
  arm drop and leg spread (arm swing and elbow bend are not fitted).  Front
  width is still 2.4 cm per side over the reference.
- **Method limits.** 48 fixed horizontal slices at fractions of standing height
  (0.04–0.86 H; no head, no feet below 4 cm); convex hull per piece (no
  concavities); a single sym arm/leg pose; the same height scaling for source
  and fitted; no left/right asymmetry beyond averaged reach; no surface,
  texture, mass or anatomy check.  The body is compared after each profile's
  own waist z-centring.  Named tapes use zone maxima/minima of the coarse 48
  slices.  All numbers are one reference — this is not a population study.
  The silhouette is a 2 mm orthographic raster (common origin) with a 4-px
  boundary-distance proxy (not a full surface distance); volume is the signed
  tetrahedron sum, area the summed triangles.
- **Licence.** The source is a local, licence-unclear reference.  Only numeric
  presets and measurements are committed; the compare pictures and GLBs stay in
  the external fitting directory.

## Files and checks

- Commit files: this document, `docs/people/presets/vicky.fpbody`,
  `docs/people/body-fit.md`, `crates/foreplay-people/src/body_fit.rs`,
  `crates/foreplay-people/examples/fit_body.rs`.
- External evidence: `/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/vicky/`
  — `vicky-nude-authored.glb` + `.fpm`, `vicky-nude-basis.glb` + `.fpm`,
  `export_body_only.py`, `inspect_*.py`, `silhouette_metrics.py`, `slice_debug.py`,
  `runs/baseline-auto/` (report, compare, fpbody, audit.jsonl), `runs/final/`
  (report, compare, fpbody, run.log), `runs/exp-core/` (matching audit),
  and the other `runs/exp-*` experiments.
- Commands run: the Blender inventory and export commands above; the exact
  `fit_body.py` command above; `cargo test --release -p foreplay-people --lib
  body_fit -- --include-ignored` (5 passed), and the same without ignored
  (4 passed, 1 ignored); the `fit_preset_check` example (temporary; loaded the
  preset and built `Person`, counts above); `silhouette_metrics.py` on the
  baseline and final FPM dumps.
- No other worktree or branch was modified.  `origin/claude/project-thread-o3j007`
  was only inspected with `git show --stat` to avoid conflicting with its
  body_shape/breast work; nothing from it was copied or merged.
