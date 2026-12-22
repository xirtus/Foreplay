# Neptune shoreline implementation proof — evidence index

Prepared 2026-12-21; updated 2026-12-22 with the visible residue mesh, alongside `../neptune-shoreline-implementation-report.html`.
All files in this folder are local evidence for that report. The report is a
status review, not a parity claim and not a fresh benchmark run.

## Current implementation evidence

- `capture-receipt.json` — existing Surf Cove capture receipt for the
  post-integration proof. Apple M5 / Metal, 1600 × 900; footprint fixture and
  bed-ledger snapshots at ticks 840 and 1220.
- `verify.log` — current integrated `--rocky-shore-verify` PASS after the lens
  post pass was wired, 2026-12-21 23:48. It records S0, footprint and bed
  numbers and ends with `verify exit 0`.
- `verify-post-lens.log` — byte-identical backup copy of that post-lens PASS.
  It validates the integration, not the still-open visual parity gap.
- `shore-tests.log` — `shore` suite: 40 passed, 0 failed, 43 filtered.
- `terrain-shore-tests.log` — `foreplay-terrain shore` suite before the builder
  additions: 18 passed, 0 failed.
- `neptune-builder-terrain-tests.log` — later terrain/builder runtime run:
  24 passed, 0 failed.
- `neptune-builder-editor-tests.log` — later editor builder run: 9 passed in
  the relevant `neptune_builder` filter; other filtered suites report zero.
- `lens-tests.log` — lens suite: 13 passed, 0 failed, 1 ignored.
- `lens-gpu-smoke.log` — ignored GPU smoke run explicitly executed: 1 passed;
  mean absolute image delta ~1.026 / 255 over 230,400 pixels.
- `snow-tests.log` — Rainline snow suite: 30 passed, 0 failed, 1 ignored.

- `residue-before-after-03.jpg` and `residue-diff-03-x8.png` — dedicated
  stranded-foam residue proof at 03. The after frame adds thin, lacy patch
  residue on wet sand above the waterline; the supplied comparison reports
  3.27% changed pixels at 03 and 0.47% at 07, with no polygons or flood.
  `after-03-wet-rock-after-backwash.png` is the refreshed full frame.
- `verify.log` (current) — post-residue PASS: 379 patches, 3,411 vertices,
  49.22 m² projected area, density-area 11.39, peak density 0.609. The
  earlier `verify-post-lens.log` is retained for history but predates the
  residue mesh.
- `capture-receipt.json` — refreshed capture: tick 840 renders 381 patches,
  3,429 vertices and 9,144 indices, area 49.55 m², density-area 11.46,
  peak 0.567. `shore_residue.rs` emits no geometry when no residue exists.
- The latest complete `shore` suite is 58 passed, 0 failed; its raw log is
  saved as `shore-tests.log` in this folder.

## Images and provenance

- `before-01-breaker.png`, `before-03-wet-rock-after-backwash.png`,
  `before-07-clear-shallows.png` — byte-identical copies of the 2026-12-20
  stable Surf Cove captures used in the original research review.
- `after-01-breaker.png`, `after-03-wet-rock-after-backwash.png`,
  `after-07-clear-shallows.png` — refreshed 2026-12-22 post-residue captures,
  1600 × 900. Scene and camera state include concurrent changes and must not
  be treated as a controlled "same frame" parity test. `after-01` is a normal
  capture in this run, not evidence of a breaker-model change.
- `before-after-01-breaker.jpg`, `before-after-03-wet-rock-after-backwash.jpg`,
  `before-after-07-clear-shallows.jpg` — refreshed side-by-side sheets.
- `after-02-rock-impact.png` and `after-02c-lens-wet.png` — refreshed
  post-residue impact frame and staged wet-lens proof; `after-02-rock-impact-dry.png`
  is the previous dry-lens reference.
- `reference-check-07.jpg` — supplied three-way visual check: 2026-12-20
  Foreplay, current Foreplay, and the Zicore/swash README hero crop. It is a
  qualitative comparison only; different engine, camera, lighting and capture
  conditions. Swash is MIT code; image credit: Zicore/swash, commit
  `339d120f44c268ef43c3d9b30b94b7cc63fcadc8`.
- `lens-dry-vs-wet.jpg` (2400 × 675) and `after-02c-lens-wet.png` — dry/wet
  lens evidence from the staged close-splash proof at the rock-impact camera.
  The wet lens is subtle; mean delta from the GPU smoke is about 1.0/255.
- `after-10a-shore-bed-before.png` and `after-10-footprint-bed.png` —
  before/after 1600 × 900 shore-bed view at the footprint capture tick.
- `10-footprints-diff-x12.png` — difference image amplifed ×12 for pixel
  inspection; it is a diagnostic aid, not an effect claim.
- `after-02-rock-impact-dry.png` — post-integration dry-lens counterpart.

## Known boundary of this evidence

No new performance profile was collected. Nested 15 cm water band, sediment
optics, underwater bubbles, shoreline tools/rills, top-down rock wetness,
moving-rock scour, a live waterfall-to-field consumer adapter and a live Study
readback from the builder are **not** landed/wired. Stranded foam residue has a
dedicated visible patch mesh now (03 proof; 07 subtle), but the water-sheet foam
is still procedural and full Swash lace parity is not claimed. See the report's
gap register for the exact scope.
