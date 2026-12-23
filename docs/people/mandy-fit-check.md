# Mandy body: end-to-end fit check

> Historical revision note: this check ran on the integrated `d320549f` base with the torso-girth
> correction. After the later master merge, `body_fit.rs` uses the newer outline-band `Profile`
> (`a2d1dc9b`); these exact numbers have not been recomputed on that newer fitter.
>
> Illustrated summary: [reference-body-measurements.html](reference-body-measurements.html#fits).
>
> Current scan-bearing baseline (64-slice probe, 20 scan components, clean body): [body-baseline.md](body-baseline.md). The preset files were replaced there; these tables remain historical.

A measured check of `scripts/people/fit_body.py` on the custom Mandy OBJ, on
`codex/genny-body-shape` after fast-forwarding to
`origin/codex/genny-anatomy-integrated` (commit `0b578257`; it includes the
Vicky check `1466b1f9`, master, metrology, face and anatomy).  Same corrected
probe and the same silhouette/volume method as [vicky-fit-check.md](vicky-fit-check.md).
Only numbers are committed; the OBJ and all dumps stay outside the repo.

## Verdict

**Not accurate enough to call an exact match; about as close as the Vicky fit.**
Corrected-measure tape error is 2.33 cm overall, with the **chest/breasts band
at 2.14 cm**, the front silhouette IoU 0.834 and side 0.839; named tapes are
still several cm out (hips +5.3 cm, chest/bust +4.9 cm, seat depth +3.0 cm,
bust depth −1.1 cm).  `shoulder_width` is pinned at −3.00 SD; everything else
is inside the limit.  Good silhouette-scale likeness, not a metrological copy.

## Source

- `/Users/xmacbookm5/Projects/persona/metahuman/mandy-body-fit/mandy-body.obj`
  — 955,230 bytes, SHA-256 `b8cfef20…177c2514`, mtime 2026-12-22 20:13.
- 17,801 `v` lines, 17,778 `f` lines: 17,776 quads + 2 triangles (the fitter
  fans them to 35,554 triangles); no `vt`, `vn`, groups or materials; 0
  material lines.  Z up, metres; bounds x ±0.6159 m, depth
  −0.1515..0.1336 m, height 0.0133..1.7903 m (1.7771 m).
- Supplied by the user as `Base female` with active shape keys, the genital
  add-on left out, on the same 17,801-vertex base as Vicky.  `~/Scans` is
  still absent, so nothing was run from it.  The file was not modified.
- The branch now also carries independent Mandy reference-form measurements
  (`docs/people/reference-form-measurements.json`); this check does not use
  them because the Vicky comparison used only the fitter's own probe.  A
  direct comparison to those measures is still to do.

## Exact command

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/.worktrees/genny-body-shape
export CARGO_TARGET_DIR=/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/target

python3 scripts/people/fit_body.py \
  /Users/xmacbookm5/Projects/persona/metahuman/mandy-body-fit/mandy-body.obj \
  --yes --no-open --out /Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/mandy/ \
  --name mandy
```

`--sex` and `--height` were left auto.  No new fit-code change was needed for
this run: the branch's torso-girth change from the Vicky check is already in
the integrated base.

Outputs (outside the repo):
[`mandy-report.txt`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/mandy/mandy-report.txt>),
[`mandy-compare.png`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/mandy/mandy-compare.png>),
[`mandy.fpbody`](</Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/mandy/mandy.fpbody>).
Committed numbers-only preset: [`docs/people/presets/mandy.fpbody`](presets/mandy.fpbody).

- alignment: up `+Z`, facing `−Y`, 1 unit/m; arms 47° below level, legs 14° apart;
- fit: **2.33 cm** corrected average tape difference (start **3.45 cm**;
  master's old sum-girth measure would give 2.67 cm for this same fit);
  135 bodies built in **6.7 s**; sex **0.037**, height **1.777 m**,
  mass **65.9 kg**, body fat 0.25;
- 48 horizontal slices 0.04–0.86 H, 19 sliders held to ±3.0.

## Per-region error (corrected torso-girth probe)

Mean absolute of the four readings, cm, over that band's slices (same bands
and arithmetic as Vicky):

| region | mean abs error, cm | band RMS | worst slice |
|---|---:|---:|---:|
| lower legs | 1.21 | 1.52 | 3.92 |
| thighs | 1.29 | 1.85 | 5.52 |
| hips/buttocks | 1.55 | 2.82 | 10.25 |
| waist/belly | 1.22 | 1.40 | 2.70 |
| chest/breasts | **2.14** | 4.54 | 17.98 |
| shoulders/neck | 1.37 | 1.71 | 4.03 |
| **overall RMS** | **2.33** | | |

Named tapes (cm):

| tape | Mandy | ours | difference |
|---|---:|---:|---:|
| height | 177.7 | 176.6 | −1.1 |
| chest / bust | 74.3 | 79.2 | **+4.9** |
| waist | 64.3 | 64.0 | −0.3 |
| hips | 110.7 | 116.0 | **+5.3** |
| thigh | 60.8 | 63.1 | +2.3 |
| calf | 40.9 | 39.4 | −1.5 |
| bust depth | 26.0 | 24.9 | −1.1 |
| seat depth | 22.7 | 25.7 | **+3.0** |

Largest per-slice misses (corrected readings; dg = half torso-girth difference,
df/db = front/back, dr = half side-reach difference; cm):

| h (fraction) | band | reading |
|---:|---|---|
| 0.738 | chest | torso girth 97.5 → 133.5, **dg +17.98** — arms merge into our torso cut (reference still separate: 160.9 sum) |
| 0.755 | chest | torso girth 98.8 → 122.5, dg +11.81 (reference sum 162.2) |
| 0.494 | hips | torso 135.4 → 114.8, dg −10.25 — reference legs separate, ours merged |
| 0.476 | hips | 127.9 → 116.0, dg −5.93 |
| 0.319 | thighs | df +4.58, db −5.52 (front/back mid-thigh) |
| 0.459 | thighs | 124.7 → 115.7, dg −4.53 |
| 0.825 | shoulders/neck | 84.4 → 76.4, dg −4.03 |
| 0.040 | lower legs | dg +2.73, df +3.92, db +2.89 (ankle/foot blend) |
| 0.773 | shoulders/neck | 117.4 → 111.0, dg −3.20 |
| 0.860 | shoulders/neck | 34.4 → 36.8, df +2.79, db +2.16 (neck base) |

The 0.738–0.755 and 0.476–0.494 H jumps are **topology steps** (arms joining the
torso, legs joining), not smooth shape error; the chest band's 2.14 cm is
mostly these plus center depth.  This is the same failure pattern as Vicky.

## Independent silhouette and 3D numbers

2 mm orthographic common-origin raster from the aligned FPM dumps, signed
tetra volume and summed triangle area (`vicky/silhouette_metrics.py` in the
external fitting dir):

| check | fit | reference |
|---|---:|---:|
| front IoU | 0.834 | 1 |
| side IoU | 0.839 | 1 |
| front mean contour distance, both ways | 1.48 / 1.22 cm | 0 |
| side mean contour distance, both ways | 1.35 / 1.33 cm | 0 |
| Hausdorff max, front / side | 9.40 / 5.80 cm | 0 |
| volume | 67,281.7 cm³ | 66,524.9 cm³ (+1.14%) |
| surface area | 17,592 cm² | 18,620 cm² (−5.5%) |
| x bounds | ±64.11 cm | ±61.59 cm (+2.52 half-span) |
| y bounds (height) | 176.55 cm | 177.71 cm (−1.16) |
| z bounds | −16.34 .. 14.51 cm | −16.08 .. 12.43 cm |

Per-band silhouette IoU (front / side): lower legs 0.790 / 0.747; thighs
0.868 / 0.893; hips/buttocks 0.875 / 0.916; waist/belly 0.732 / 0.897;
chest/breasts 0.861 / 0.941; shoulders/neck 0.878 / 0.762.  The front waist
and lower legs and the side lower legs/neck are the weakest bands.  The
front side extends more than the source (our arms wider) and the fit is a
little too deep front-and-back at the chest/shoulder.

## Sliders (σ among adults)

`*` = pinned at the ±3.0 fit limit.

| slider | value | slider | value |
|---|---:|---|---:|
| shoulder_width | −3.00* | buttocks | −0.19 |
| shoulder_slope | −0.93 | buttock_lift | +0.22 |
| neck | −2.28 | thighs | +1.37 |
| ribcage | +0.13 | calves | +1.96 |
| back | +2.01 | upper_arms | −2.31 |
| chest | +0.76 | forearms | −1.99 |
| bust | +1.38 | leg_length | −0.30 |
| bust_lift | +1.13 | arm_length | −0.65 |
| waist | +0.21 | hips | +1.56 |
| belly | +1.11 | | |

Only `shoulder_width` is at a limit; the fit is not broadly out of range.
Residual errors are therefore mostly measurement/control-shape limits (chest
topology, hip girth, thigh front-back) rather than one pinned slider.

## Anatomy

The committed preset loads as a `BodyPreset` and `Person::new(&preset.recipe(1))`
succeeds with the generated Genny anatomy: **222 bones, 86 muscle groups, 3612
muscle vertices, 1096 tets, 1368 skin vertices, 2608 skin triangles**;
`pose(rest)` returns 18,439 vertices / 36,874 triangles.  No construction,
pose or anatomy error.  Every candidate during the fit also went through this
path.  This is not a claim about pelvic/internal anatomy parity or tissue
solving.

## Simple improvement tried

With `shoulder_width` pinned, widening the fitting slider limit 3 → 4 (a
one-line experiment, not committed) did move it to −3.31: RMS 2.335 → 2.271,
volume error 757 → 431 cm³, hips/waist/chest bands slightly better — **but**
front IoU 0.834 → 0.830 (boundary distance 1.48 → 1.51 cm) and side IoU
0.839 → 0.838, shoulders/neck and thighs worse.  Not a clear win, and Vicky
had already shown the wider limit does not generalise; rejected.  No other
fit-code change was made for Mandy.

## Limits

Same as Vicky: 48 convex-hull horizontal slices at 0.04–0.86 H; no head/face
fit (and no feet below 4 cm); only arm-drop and leg-spread pose matching; no
left/right asymmetry beyond averaged reach; no surface/texture/anatomy
measurement; single reference; 2 mm silhouette and finite-difference
boundary distances, tetra volume, triangle area.  The OBJ is a local,
licence-unclear asset — no mesh, texture or weights were copied into the repo.
The metrology branch's independent Mandy reference-form numbers were not
folded into this check.  `~/Scans` remains absent and was not used.

Files: this document, [`docs/people/presets/mandy.fpbody`](presets/mandy.fpbody).
External: `/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/mandy/`
(`audit.jsonl`, `audit-summary.txt`, `silhouette.txt`, dumps, compare,
`exp-limit4/`).  Tests from the Vicky change still pass on the integrated base.
