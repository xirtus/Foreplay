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

| File | Season | What changes |
|---|---|---|
| [winter-snow-control.png](winter-snow-control.png) | winter | Same camera/time; zero intensity |
| [winter-snow.png](winter-snow.png) | winter | Snow 0.95, 68,400 instances, 5,472 in the 5 m near shell |
| [winter-snow-close.png](winter-snow-close.png) | winter | Creek camera; the crystal proof below comes from this shot |
| [winter-sleet.png](winter-sleet.png) | winter | Snow 0.78 + rain 0.22 |
| [summer-rain-control.png](summer-rain-control.png) | summer | Same camera/time; zero intensity |
| [summer-rain.png](summer-rain.png) | summer | Rain 0.95, 45,600 instances, shutter 1/48 s |

The zero-intensity pairs are the evidence that the effect is the new pass and not the archive
baseline or image noise. [`diff-analysis.json`](diff-analysis.json) is the machine-readable result
of the same-camera RGB subtraction, threshold 20/765, joining blobs within 2 px:

| pair | changed pixels | blobs | largest blob | maximum RGB-sum delta |
|---|---:|---:|---:|---:|
| winter snow vs control | 2,951 | 892 | 50 px | 691 |
| summer rain vs control | 7,243 | 1,341 | 81 px | 377 |

These are footprint counts, not a particle count or coverage percentage. The bounding boxes of the
largest blobs are in the JSON; the
[`winter-snow-sixfold-detail.png`](winter-snow-sixfold-detail.png) crop is from
`winter-snow-close.png` at source pixels (247,312)–(326,391), enlarged 6× with nearest-neighbour
sampling. [summer-rain-streak-detail.png](summer-rain-streak-detail.png) is the 80 × 80 source
crop at (297,133) enlarged the same way. The zoom is for inspection only.

## What to look at / what is still missing

- The snow view contains fine subpixel flakes, a few larger star/dendrite reads, and depth
  occlusion by rock and trees; the sixfold crystal is visible before enlargement.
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
  shots, fixed camera/time and receipt; [live weather mapping](../../../../crates/foreplay-player/src/bin/rainline/graphics.rs#L2921).
- [Mode wiring](../../../../crates/foreplay-player/src/bin/rainline/main.rs#L967) —
  `--capture-precipitation OUTPUT_DIR`.
