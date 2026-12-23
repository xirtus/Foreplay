# Sculpted-body fit + dense wrap — current six-reference gate

**Date:** 2026-12-23 (integration lane). **Status: FAIL for the full silhouette with `keep_head`** — the forehead/skull is no longer the reference head, so the all-view silhouette gate cannot reach 0.99. Read the body-only and surface rows alongside it. The exact machine-readable output is [body-wrap-gate.json](body-wrap-gate.json); the compact tables are [body-wrap-gate.md](body-wrap-gate.md).

## How to reproduce (one command)

```sh
scripts/people/genny_body_gate.sh            # RUN_ROOT defaults to the local fitting scratch dir
# or: cargo run --release -p foreplay-people --example genny_body_gate -- \
#   --root RUN_ROOT --body-cut-frac 0.88 --out docs/people/body-wrap-gate.json --md docs/people/body-wrap-gate.md
```

Each case is `source.fpm` (the aligned reference), `unwrapped.fpm` and `wrapped.fpm` (our fit / wrapped body in the same posed frame), written by `body_wrap_metrics`. `metric-options.txt` records `passes`, `keep_head`, `keep_hands`, `sex`, `face_from` and `source`; the gate prints `?` when an old run did not record a flag. Missing inputs fail with the exact path. `--self-test` checks the raster, point-triangle distance and BVH on synthetic geometry without any reference data.

Metrics: seven-view 2 mm common-origin silhouette IoU (front, side, back, and held-out 30/60/120/150 degrees about vertical), and exact vertex-to-triangle-surface distance both ways (no outlier trimming); symmetric mean = average of the two directions; normalized similarity = 100 × (1 − symmetric mean / stature). **PASS requires mean IoU ≥ 0.99 AND every view ≥ 0.99.** Surface distance is reported separately and never hidden by an IoU pass.

## Full silhouette after the latest keep-head/keep-hands 8-pass wraps

| ref | passes | keep_head | keep_hands | front | side | back | 30° | 60° | 120° | 150° | mean IoU | min IoU | gate |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| vicky | 8 | true | true | 0.98908 | 0.98700 | 0.98892 | 0.99153 | 0.98935 | 0.98919 | 0.99081 | **0.98941** | **0.98700** | **FAIL** |
| mandy | 8 | true | true | 0.99113 | 0.98906 | 0.99110 | 0.99208 | 0.98987 | 0.98944 | 0.99213 | **0.99069** | **0.98906** | **FAIL** |
| nicole | 8 | true | true | 0.98728 | 0.98722 | 0.98769 | 0.99208 | 0.99025 | 0.99052 | 0.99197 | **0.98957** | **0.98722** | **FAIL** |
| jason | 8 | true | true | 0.99083 | 0.98634 | 0.99098 | 0.99189 | 0.98860 | 0.98849 | 0.99193 | **0.98987** | **0.98634** | **FAIL** |
| james | 8 | true | true | 0.99024 | 0.98506 | 0.99024 | 0.99140 | 0.98901 | 0.98903 | 0.99150 | **0.98950** | **0.98506** | **FAIL** |
| halloween | 8 | true | true | 0.98705 | 0.97934 | 0.98708 | 0.98604 | 0.98516 | 0.98463 | 0.98592 | **0.98503** | **0.97934** | **FAIL** |

All six runs are `sculpt=1`, `measured=1`, `keep_head=true`, `keep_hands=true`, eight accumulated wrap passes; presets carry the fitted face + dense face warp. **No full-silhouette pass.** The gap is the head: the fitted own head is larger and a different skull dome than the reference the wrap no longer copies. James is the last-verified pre-relaunch wrap (`metric-options.txt` only has `passes=8`, so the gate prints `?` for its flags); the relaunch outputs were lost from the scratch dir. The five others are the new current-code runs.

## Supplementary body-only silhouette (everything below 0.88 × stature)

The head/face is judged by its own gate; this cut is a diagnostic, not the primary pass condition.

| ref | body mean IoU | body min IoU | body-pass |
|---|---:|---:|---|
| vicky | 0.99336 | 0.99188 | PASS |
| mandy | 0.99389 | 0.99291 | PASS |
| nicole | 0.99220 | 0.98818 | FAIL |
| jason | 0.99366 | 0.99301 | PASS |
| james | 0.99417 | 0.99369 | PASS |
| halloween | 0.99135 | 0.99029 | PASS |

Body-only 5/6 pass; Nicole is 0.98818 at the front and 0.98841 at the back — a residual body silhouette gap (crotch/thigh region), not the head. Halloween is the full-silhouette worst case: side 0.97934.

## Before → after (same fit and gate inputs)

| ref | unwrapped mean / min IoU | wrapped mean / min IoU | our→ref mean mm before → after | ref→ours mean mm before → after |
|---|---:|---:|---:|---:|
| vicky | 0.79846 / 0.74791 | 0.98941 / 0.98700 | 22.68 → 1.90 | 20.80 → 3.54 |
| mandy | 0.86200 / 0.84263 | 0.99069 / 0.98906 | 11.91 → 1.27 | 13.98 → 3.05 |
| nicole | 0.87340 / 0.86232 | 0.98957 / 0.98722 | 9.03 → 1.41 | 8.24 → 1.53 |
| jason | 0.88095 / 0.85641 | 0.98987 / 0.98634 | 12.74 → 2.26 | 12.44 → 5.94 |
| james | 0.85120 / 0.77958 | 0.98950 / 0.98506 | 29.13 → 1.86 | 23.86 → 1.85 |
| halloween | 0.87436 / 0.83705 | 0.98503 / 0.97934 | 11.41 → 2.26 | 10.17 → 2.86 |

## Surface distance after the wrap (2 mm IoU can hide these)

| ref | our→ref mean / p95 / max mm | ref→ours mean / p95 / max mm | symmetric mean mm | normalized similarity |
|---|---:|---:|---:|---:|
| vicky | 1.895 / 9.363 / 27.3 | 3.542 / 16.499 / 59.0 | 2.719 | 99.847 % |
| mandy | 1.266 / 5.063 / 24.1 | 3.050 / 16.306 / 48.2 | 2.158 | 99.879 % |
| nicole | 1.414 / 6.324 / 14.8 | 1.532 / 6.324 / 36.2 | 1.473 | 99.913 % |
| jason | 2.261 / 11.389 / 34.5 | 5.939 / 29.068 / 63.2 | 4.100 | 99.780 % |
| james | 1.864 / 9.501 / 23.1 | 1.846 / 9.126 / 33.7 | 1.855 | 99.894 % |
| halloween | 2.255 / 8.544 / 27.6 | 2.864 / 11.263 / 50.6 | 2.560 | 99.848 % |

Jason is the worst tail: ref→ours p95 29.1 mm, max 63.2 mm (an uncovered reference patch), symmetric mean 4.10 mm; its body IoU still passes. Vicky/Mandy ref→ours p95 ≈16.5/16.3 mm. Surface mean p95 is a real limit even where IoU looks close to 1.

## Face after the current presets (keep-head wrap ON)

`genny_face_gate --out docs/people/body-wrap-gate-faces.json` on the shipped presets (with the wrap):

| ref | facial H ref→built (err mm) | face W ref→built (err) | jaw W ref→built (err) | nasal L ref→built (err) | landmark RMS mm | likeness % | gate |
|---|---:|---:|---:|---:|---:|---:|---|
| vicky | 109.75→118.25 (+8.50) | 123.25→125.08 (+1.83) | 92.52→98.25 (+5.73) | 51.01→49.76 (−1.25) | 16.095 | **85.33** | FAIL |
| mandy | 121.50→123.75 (+2.25) | 130.40→133.29 (+2.89) | 110.50→105.56 (−4.94) | 61.94→61.21 (−0.73) | 5.154 | **95.76** | FAIL |
| nicole | 115.00→120.50 (+5.50) | 127.98→129.68 (+1.70) | 95.22→97.65 (+2.43) | 51.46→53.48 (+2.02) | 8.076 | **92.98** | FAIL |
| jason | 134.00→137.75 (+3.75) | 128.68→128.76 (+0.08) | 99.39→105.45 (+6.06) | 66.86→65.63 (−1.23) | 8.428 | **93.71** | FAIL |
| james | 118.75→118.50 (−0.25) | 122.22→120.28 (−1.94) | 95.02→98.18 (+3.16) | 62.12→59.39 (−2.73) | 12.313 | **89.63** | FAIL |
| halloween | 119.50→122.50 (+3.00) | 120.32→121.39 (+1.07) | 98.63→97.35 (−1.28) | 63.04→61.55 (−1.49) | n/a | n/a | n/a |

The face shape gate now **fails 5/6** (Halloween cannot be recomputed: its reference landmarks are not in `reference-face-measurements.json`).
Turning the wrap off (`genny_face_gate --no-wrap`) gives: Vicky 1.256 mm / 98.86 %, Mandy 0.804 / 99.34 %,
Nicole 0.994 / 99.14 %, Jason 1.215 / 99.09 %, James 0.871 / 99.27 % — the post-refit unwrapped presets are
close to the old face fit, so the damage is the **keep_head whole-head move/grow in the wrap**, which is
supposed to be a pure similarity but measurably distorts the face. Do not cite the previous
98.77–99.30 % numbers as "current" (those were the old pre-body-fit presets without the wrap).
The recorded 99.21–99.43 % table is also **unreproducible**: a bisect at its own commit e1776f3d gives the
same Vicky landmarks and RMS 1.224 mm vs the recorded 0.862 mm. See the correction in
[reference-face-fits.md](reference-face-fits.md).

Absolute size is now closer than before because the wrap shrinks the head: facial height is +1.75…+8.5 mm
too large (except Halloween), face width −1.46…+2.89 mm, jaw ±6 mm, nasal length ±2 mm. Without the wrap
they were still 7–13 mm large. This is not a face-size pass yet.

## Known gaps / stop-ship

- **Full silhouette fails all six with keep_head** (means 0.98503–0.99069). No pass is claimed.
- **Face shape fails the wrapped presets 5/6** (85.33–95.76 %; James 89.76 %) — keep_head moves/grows the whole head and distorts the face; without the wrap the numbers are 98.86–99.34 %. The recorded 99.2–99.4 % is unreproducible at its own commit.
- **Body-only fails Nicole** (min 0.98818 front/back). Halloween body-only passes narrowly (0.99029).
- **Surface tail**: Jason ref→ours p95 29.1 mm; Vicky/Mandy ~16 mm. Mean symmetric 1.47–4.10 mm.
- **Face shape gate stale**, absolute face 7–13 mm too large (facial height), face width +6–13.5 mm, jaw +1.8–13.2 mm; eye spacing (IPD) 4–11 mm too wide as documented in reference-face-fits.md — no new eye control was added.
- **Post-wrap vulva rebuild (fixed after the pose-coupling gate report):** after ~3 passes the wrapped crotch raises `y_bot` (Vicky 1960/19481 samples miss; wrapped window 0.9146..0.9524 while the pubis-anchored aperture ellipse is at 0.8627), so the aperture cut touched the grid border and the old `hole_ok` fallback closed the sheet with NO introitus (`pelvic_verts == 19481 = 121x161`). Now `add_rest_offsets` carries the pubic landmark by the mean anchor wrap displacement (pose-coupling 51efdd44), and `female()` re-registers `y_pubis` when the aperture ellipse is outside the sampled window (normal bodies unchanged: the ellipse is already inside). Wrapped reload gives `pelvic_verts` Vicky 19679, Mandy 19667, Nicole 19655, men 1876 — introitus/rim retained. If even the shifted build fails, rebuild keeps the previous bind-anchored layer instead of panicking, and `body_wrap_check` flags any 0-vertex (empty) layer. Lib 11 + people integration 25 green.
- **Crotch resurfacing blocker (lead):** corrected genital targets lie 10–79 mm inside the current crotch body; the body lane likely needs a crotch reshape (another agent working).
- **Cross-lane placement finding (lead)**: clit centre ~0.4952H vs reference 0.5089H (~23 mm low), tet anus anchor 0.4511H vs ~0.5036H (~87 mm low), clit→anus 73 mm vs ~9 mm. Do not ship until joint re-registration.
- **Wrap is not process-deterministic**: refitting can land a different local optimum (this run refit from scratch: new fits, new mass/height etc.). The committed `.fpbody` + `.fpwrap` pair is deterministic; `body_wrap_check` confirms same rest skin twice, 18,439 offsets, face=true, pelvic_verts > 0.

## Merge/reproduce notes

- Presets in `presets/` are the new sculpted-body fits (`sculpt=1`, `measured=1`, `head_size`, `calves`, detail cm lines), the fitted `face` + `face_warp` lines copied from the prior preset, plus a numeric `NAME.fpwrap` sidecar (18,439 offsets). No reference asset is committed.
- New presets are the 8-pass `keep_head`/`keep_hands` runs of 2026-12-23 (integration lane), fit from: Vicky `vicky/vicky-nude-authored.fpm`, Mandy `mandy/dump.fpm.src.fpm`, Nicole/Jason/James/Halloween `reference-baseline/*-clean.fpm` (James `--sex man`). The old cleaned-source Vicky/Mandy silhouette below is due to the excised genital triangle hole (documented in the 8f baseline history).
- Commands (from the repo root): `body_wrap_metrics BACKEND.fpm RUN_ROOT/NAME --passes 8 --keep-head --face-from docs/people/presets/NAME.fpbody` (`--sex man` for James); then install the produced preset/wrap and set `name = "<name>"`.
- `cargo test -p foreplay-people --lib` includes the fixed vulva boundary gate (outer perimeter + one throat loop) and the pelvic paths.

## What changed in this lane (commits)

- `bf1d9fe7` boundary test fixed structurally (560 outer grid perimeter + one 58-vertex throat ring; stale 560-only assertion).
- `13c6c483` measured body + fitted face now skips the calf sculpt again (`from_measured` path).
- `b33a14e2` aperture cell-boundary validation; fit candidates no longer panic when y_bot raises the aperture across the grid border.
- `d73d8a15` one-command exact body gate + face absolute gate + wrap metric options.
- `41c93d81` wrapped crotch may leave the vulva grid: fallible build, keep old layer, no panic; partial preset save.
- Current: gate JSON/md + refreshed presets for the five valid wraps (James relaunch pending at commit time — fill in when it finishes).
