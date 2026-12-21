# Provenance notes — Neptune / Swash shoreline review

Prepared 2026-12-21 for the Foreplay engine R&D review. The report is
`../neptune-swash-shoreline-review.html`; the manifest beside this note records
pixel sizes and SHA-256 digests.

## Current Foreplay evidence

- Five full-frame Surf Cove captures were supplied with the study: `01-breaker.png`,
  `02-rock-impact.png`, `03-wet-rock-after-backwash.png`,
  `04-same-tick-dry-rock-control.png` and `07-clear-shallows.png`. They are copied
  without modification under clearer names. Their original capture set is the
  root-supplied 2026-12-20 Fernbank shoreline run at 1600 × 900.
- `surf-cove-capture-receipt.json` is an unmodified copy of that run's
  `receipt.json`. It records the Apple M5 / Metal adapter, 1600 × 900 frames,
  capture ticks, a `volume_residual_m3` of `0.000018426435726581758`, 21 rock
  impacts, and a rendered crest at z = -8.577879905700684 m. These are existing
  study outputs, not measurements collected for this report.
- Three close-ups (`surf-cove-foam-detail.jpg`, `surf-cove-wet-edge-detail.jpg`)
  are ffmpeg crops of those copies. The crop rectangles are recorded in the
  manifest. No colour grade, retouch, in-painting, or label was applied to the
  pixels.

## Swash evidence and attribution

- Source checkout: Zicore/swash commit
  `339d120f44c268ef43c3d9b30b94b7cc63fcadc8`.
  Project: <https://github.com/Zicore/swash>. MIT license for its code is copied
  as `SWASH-LICENSE.txt`; third-party asset notices are copied as
  `SWASH-CREDITS.md`.
- `swash-hero.jpg` is the README's `docs/images/swash.jpg` at that commit,
  reproduced for review with credit to Zicore/swash. The file is copied
  byte-for-byte and linked to the project page in the report.
- `swash-wet-edge-detail.jpg` is an ffmpeg crop of that image, recorded above.
- No Swash source code, texture, mesh, sound, or scan was copied into Foreplay.
  The report proposes semantic reimplementation only. No Swash measurement is
  presented as a Foreplay benchmark.

## Source caveat

The MIT license covers Swash's own code and assets as stated in its LICENSE and
CREDITS files; third-party items retain their own terms. The report's code and
line references are for research attribution. This note is provenance, not
legal advice.
