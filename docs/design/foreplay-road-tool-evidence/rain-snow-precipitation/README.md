# Rainline precipitation — native capture, 2026-12-21

Real offscreen render from the native Rainline app on Apple M5 / Metal, 1440 × 900. One fixed time
(5.25 s) per shot, real seasonal world/materials and the live `PrecipitationPass`; these are not
composited look-dev images. Read [`receipt.json`](receipt.json) for the camera, weather inputs,
active counts, billboard LOD counts, image fingerprints and capture wall times.

## Reproduce

```sh
cargo test --locked -p foreplay-render --lib precipitation -- --nocapture
rm -rf /tmp/rainline-precipitation
cargo run --locked -p foreplay-player --bin rainline -- --capture-precipitation /tmp/rainline-precipitation
python3 scripts/review/rainline_precipitation_diff.py /tmp/rainline-precipitation --out /tmp/rainline-precipitation/diff-analysis.json
```

The test binary reports `test result: ok. 9 passed`; the live hardware arm printed
`precipitation GPU validation: 415 lit pixels, brightest sum 741`. That is a presence/regression
test, not a timing benchmark. The saved run is [`test-receipt.txt`](test-receipt.txt).
`capture_wall_ms` in the receipt covers the complete capture frame
including readback, so it is **not** the GPU cost of the precipitation pass. GPU timestamp
measurement is still open.

## Shots

| File | Season / role | What changes |
|---|---|---|
| [winter-snow-control.png](winter-snow-control.png) | winter / vista control | Same camera/time; zero intensity |
| [winter-snow.png](winter-snow.png) | winter / vista live | Snow 0.95, 68,400 instances, 5,472 in the 5 m near shell |
| [winter-snow-close-control.png](winter-snow-close-control.png) | winter / creek control | Same camera/time; zero intensity |
| [winter-snow-close.png](winter-snow-close.png) | winter / creek live | Creek camera; crystal proof below comes from this shot |
| [winter-snow-flakes-control.png](winter-snow-flakes-control.png) | winter / detail control | Same camera/time; zero intensity |
| [winter-snow-flakes.png](winter-snow-flakes.png) | winter / detail live | 34° camera into the dark waterfall rock; 16% / 3.2 m near shell (10,944 near candidates) on the same deterministic 68,400 ids |
| [winter-sleet.png](winter-sleet.png) | winter / creek live | Snow 0.78 + rain 0.22; compare with the creek control |
| [summer-rain-control.png](summer-rain-control.png) | summer / vista control | Same camera/time; zero intensity |
| [summer-rain.png](summer-rain.png) | summer / vista live | Rain 0.95, 45,600 instances, shutter 1/48 s |

The detail shot's near-shell fraction/extent is presentation-only: it redistributes the same
deterministic particle ids and keeps every physical diameter and speed sample. It is not extra
weather or a mass/wetness source. Receipt fields `role`, `view`, `control` and `near_shell_note`
make the pairing and bias explicit.

The zero-intensity pairs are the evidence that the effect is the new pass and not the archive
baseline or image noise. [`diff-analysis.json`](diff-analysis.json) is the machine-readable result
of the same-camera RGB subtraction, threshold 20/765, joining blobs within 2 px:

| pair | changed pixels | blobs | largest blob | maximum RGB-sum delta |
|---|---:|---:|---:|---:|
| winter snow vs control | 2,952 | 892 | 50 px | 691 |
| winter snow close vs control | 3,154 | 919 | 104 px | 606 |
| winter snow flakes vs control | 11,937 | 1,084 | 1,204 px | 616 |
| winter sleet vs close control | 2,711 | 765 | 75 px | 548 |
| summer rain vs control | 7,244 | 1,342 | 81 px | 377 |

These are footprint counts, not a particle count or coverage percentage. The bounding boxes of the
largest blobs are in the JSON; the
[`winter-snow-sixfold-detail.png`](winter-snow-sixfold-detail.png) crop is from
`winter-snow-close.png` at source pixels (247,312)–(326,391), enlarged 6× with nearest-neighbour
sampling. [winter-snow-flakes-detail.png](winter-snow-flakes-detail.png) is the 480 × 360 source
crop at (0,300) from the detail shot, enlarged 2×. The
[summer-rain-streak-detail.png](summer-rain-streak-detail.png) is the 80 × 80 source crop at
(297,133) enlarged 6×. The zoom is for inspection only.

## What to look at / what is still missing

- The snow view contains fine subpixel flakes, a few larger star/dendrite reads, and depth
  occlusion by rock and trees; the sixfold crystal is visible before enlargement.
- The 34° detail view has a readable field of distinct sixfold stars and varied habits on the
  dark waterfall rock; many smaller blobs in the same frame are subpixel splats. Its near bias is
  stronger than normal gameplay weather and is labelled as a presentation-only shell.
- The rain view has faint velocity-aligned streaks of different lengths from the size speed
  distribution; shutter changes should scale their length rather than their brightness alone.
- Snowflakes near camera are still flat sprites. There is no liquid-lens refraction, splash
  crown/Worthington jet, soft depth intersection, near-ground spindrift mass pass, or GPU
  timestamp proof in this slice. See [the raindrop study](../../raindrop-houdini-perfection.md)
  and the gates in [the research report](../../rain-snow-powder-realism.md).
- The current pass is presentation-only and does not add/remove shared snowpack mass or wetness.

## Implementation anchors

- [Live shared pass](../../../../crates/foreplay-render/src/precipitation.rs#L1057) — wgpu 30,
  two depth-tested instanced draws, no depth write; snow SDF LOD and rain streak path.
- [Rainline capture](../../../../crates/foreplay-player/src/bin/rainline/graphics.rs#L2692) —
  shots, fixed camera/time and receipt; [live weather mapping](../../../../crates/foreplay-player/src/bin/rainline/graphics.rs#L2980).
- [Mode wiring](../../../../crates/foreplay-player/src/bin/rainline/main.rs#L966) —
  `--capture-precipitation OUTPUT_DIR`.
