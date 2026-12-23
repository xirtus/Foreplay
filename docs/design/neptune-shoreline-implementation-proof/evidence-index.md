# Neptune shoreline implementation proof — evidence index

Prepared 2026-12-21; updated 2026-12-22 with the visible residue mesh and the live sand-tool pass, alongside `../neptune-shoreline-implementation-report.html`.
All files in this folder are local evidence for that report. The report is a
status review, not a parity claim and not a fresh benchmark run.

**Claude pickup:** read [`../neptune-shoreline-claude-handoff.md`](../neptune-shoreline-claude-handoff.md)
for the exact band-on blocker, commands, rejected attempts and acceptance gate.
The rejected-attempt screenshots and receipts are in [`rejected/`](rejected/).

## Current implementation evidence

- `capture-receipt.json` — current Surf Cove capture receipt. Apple M5 / Metal,
  1600 × 900; footprint and bed-ledger snapshots at ticks 840 and 1220, plus
  `sand_tools` and `shore_bed_after_tools`. At tick 840: 8 tool operations,
  bucket 0.0072 → 0.00374555 m³, bucket balance error 0, source spent
  0.0078 m³, closure −1.76 × 10⁻⁷ m³.
- `verify.log` — current integrated `--rocky-shore-verify` PASS after residue,
  lens and sand tools. It records S0, footprint and bed numbers, the residue
  mesh (379 patches, 3,411 vertices, 49.22 m², density-area 11.39, peak
  0.609), and `sand_tools_fixture` (5 operations, closed source budget), then
  `exit=0`. This is the proof to quote for the latest tools pass.
- `verify-post-lens.log` — historical copy of the earlier 2026-12-21 23:48
  post-lens PASS, before residue and tools. It is not the current verify log.
- `shore-tests.log` — complete `shore` suite on the handoff HEAD, after
  residue and sand tools: 65 passed, 0 failed, 45 filtered; 195.61 s.
- `shore-bed-tools-tests.log` — focused `shore_bed` tests after sand tools:
  18 passed, 0 failed, 92 filtered; 60.47 s. Covers dig, pour budget, wall,
  downhill rill and ledger, smooth conservation, invalid arguments without
  mutation, and deterministic snapshot round-trip.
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
- `capture-receipt.json` — refreshed capture: tick 840 renders 381 patches,
  3,429 vertices and 9,144 indices, area 49.55 m², density-area 11.46,
  peak 0.567. `shore_residue.rs` emits no geometry when no residue exists.
- The latest complete `shore` suite is 65 passed, 0 failed; its raw log is
  saved as `shore-tests.log` in this folder. The focused `shore_bed` tool
  tests are 18 passed in `shore-bed-tools-tests.log`.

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
- `after-12-sand-tools.png` — live sand-tool proof at the 840 tick fixture.
  Soft but readable dark relief; 8 operations (Dig / Pour / Wall / Rill /
  Smooth). Rill is a geometry cut only, not a live flowing-water rill.
- `after-02-rock-impact-dry.png` — post-integration dry-lens counterpart.

## Known boundary of this evidence

No new performance profile was collected. Nested 15 cm water band, sediment
optics, underwater bubbles, actual water flow in a cut rill, river/sweep,
top-down rock wetness, moving-rock scour, a live waterfall-to-field consumer
adapter and a live Study readback from the builder are **not** landed/wired.
Dig / Pour / Flatten / Wall / Rill geometry and the budgeted ledger are live;
the rill is a geometry cut only. Stranded foam residue has a dedicated visible
patch mesh now (03 proof; 07 subtle), but the water-sheet foam is still
procedural and full Swash lace parity is not claimed. See the report's gap
register for the exact scope.
