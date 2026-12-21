# Rainline near-drop liquid lens — first native proof, 2026-12-21

Native offscreen capture from Rainline on Apple M5 / Metal, 1440 × 900, one
fixed time (5.25 s), summer season. These are the real creek world and the
live `PrecipitationLensPass`. The lens is an optical presentation LOD of the
same deterministic 0.5–5 mm rain ids as the ordinary streak pass.

Reproduce into a fresh directory:

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-rain-lens /tmp/rainline-rain-lens
```

The capture uses a creek-eye camera (eye `[2.8, 2.84, -7.9]`, target
`[-2.631923, 4.150088, -23.04188]`, 50° vertical FOV) aimed so candidate 563's
fixed screen position crosses a leaf/sky edge. `receipt.json` is the
machine-readable source for all cameras, weather, gate inputs, candidates,
fingerprints and capture wall times.

## Shots

| File | Shutter | Lens state | What happens |
|---|---:|---|---|
| [shutter-control.png](shutter-control.png) | 1/48 s | off | Default streak-only gameplay weather |
| [shutter-gate-closed.png](shutter-gate-closed.png) | 1/48 s | on, 1024 candidates | Gate yields 0 candidates and no lens pixels pass the threshold |
| [hero-control.png](hero-control.png) | 1/2000 s | off | Same-camera high-shutter streak control |
| [hero.png](hero.png) | 1/2000 s | on, 1024 candidates | 2 gated hero candidates: id 563 (4.03 mm, 10.63 px, smear 1.084 diameters) and id 528 (4.36 mm, 7.22 px) |
| [field-control.png](field-control.png) | 1/4000 s | off | Same-camera field control |
| [field.png](field.png) | 1/4000 s | on, 1024 candidates | 68 gated candidates at the tighter shutter |

The lens partition is **presentation-only**: positions are a deterministic
screen-space near set derived from the same rain ids; diameters, terminal
speeds and wind scales are the ordinary `rain_sample` values. When a candidate
passes the diameter and shutter gate, `rain_vertex` removes that id from the
normal streak draw so the lens is not a second rain source. The default
`PrecipitationLensSettings` has `enabled=false`, `candidate_count=0`,
`strength=0` and is a no-op.

## Control subtraction

Same camera, same time, same weather; 8-bit RGB absolute sum, threshold
20/765. These are footprint counts, not particle counts or a GPU timing.

| pair | changed pixels (>20) | changed bbox px | max RGB-sum delta |
|---|---:|---|---:|
| shutter-gate-closed vs shutter-control | 0 | — | 13 |
| hero vs hero-control | 106 | [154, 331, 1104, 899] | 316 |
| field vs field-control | 672 | [40, 96, 1419, 899] | 379 |

The gate-closed pair has no pixel over threshold 20 (the 13 residual is the
existing low-level whole-frame simulation noise between sequential stills).
`PrecipitationUniforms` for the default settings are byte-identical to the
pre-lens uniforms in the unit test. The pre-existing nine-shot capture still
produces all nine files ([precipitation-regression-diff.json](precipitation-regression-diff.json)): winter snow
2952, close snow 3157, snow detail 11933, sleet 2715, summer rain 7243 — within
the small run-to-run variation of the old evidence (2952 / 3154 / 11937 /
2711 / 7244), with no lens fields in its receipt.

## Hero geometry and crops

Candidate 563 is at screen UV `[0.763974, 0.373855]`, 4.03 mm at 10.63 px. Its
local changed-pixel box is 7 × 11 px (`[1098,331]-[1104,341]`); the larger
bbox above includes candidate 528 at the frame edge. The lens bends the leaf
edge behind it and shows a small magenta/cyan fringe from the hero dispersion
tap. The source crop is:

- [hero-context-lens.png](hero-context-lens.png) / [hero-context-control.png](hero-context-control.png): 320 × 240 at (940, 216), enlarged 3× nearest.
- [hero-detail-lens.png](hero-detail-lens.png) / [hero-detail-control.png](hero-detail-control.png): 80 × 80 at (1060, 297), enlarged 6× nearest.

## Tests and limits

[test-receipt.txt](test-receipt.txt): **13 passed, 0 failed** —
`cargo test --locked -p foreplay-render --lib precipitation -- --nocapture`.
The live GPU lens validation reported `174 lit pixels, brightest sum 454`; the
pre-existing snow validation reported `415 lit pixels, brightest sum 741`.

Known first-slice limits:

- The refraction source is `FrameTargets.opaque`; transparent water, falls
  and spray are not in the refracted image. The lens pass is after
  falls/spray, samples the earlier opaque/depth views, and is depth-tested
  against `main_depth` (LessEqual, no depth write).
- No TAA/motion vectors, no depth-of-field blur gate in this renderer, no
  screen-space copy/mip pyramid: the four blurred taps sample the linear
  filter directly. Six scene taps total (four blur + two dispersion).
- The first slice is a preview capture only (`--capture-rain-lens`), not a
  gameplay default. There is no wetness/collision/mass effect and no splash.
- `capture_wall_ms` includes CPU readback and frame setup and is not a GPU
  timestamp. GPU p95/copy cost is still unmeasured.
