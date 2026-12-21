# Raindrop near-lens tier: first live implementation

**Delivered · 2026-12-21.** This is the first practical slice of
[the raindrop plan](raindrop-houdini-perfection.md) (and its
[image-proof companion](raindrop-houdini-perfection.html)). It is a
high-shutter, preview-only near-drop lens tier in the live shared precipitation
renderer. It is not the full Houdini-quality splash/optics target.

## What shipped

- **`PrecipitationLensPass`** in
  [`foreplay-render/src/precipitation.rs`](../../crates/foreplay-render/src/precipitation.rs)
  is a separate wgpu 30 render pipeline. It uses spherical-cap/oblate-cap
  silhouettes, a Gaussian height/normal proxy, six scene taps (four blur taps
  plus two chromatic-offset taps), a Schlick Fresnel rim with a sky/ambient
  reflection, and a subtle hero-tier RGB offset.
- **`PrecipitationLensSettings`** is off by default
  (`enabled=false, candidate_count=0, strength=0`). The existing
  `PrecipitationPass::draw` uses exactly the previous uniform path. The new
  `draw_with_lens` path passes the lens settings to `rain_vertex`, where a
  candidate id is culled from the ordinary streak draw **only when it passes
  the lens gate**. A closed gate or a disabled lens therefore leaves the
  streak population alone.
- **Same rain field, two populations.** Near candidates are the first
  `candidate_count` deterministic rain ids (max 1024). They reuse the normal
  `rain_sample` diameters, terminal speeds and wind scales. Their screen-space
  near positions are a presentation-only LOD bias; they are not additional
  weather, wetness, collision or mass. This follows the study's warning that
  a 512-candidate near lens pool is roughly 207× the physical drop density.
- **Continuous gates.** `rain_lens_size_gate_px` is zero below 3 px, rises
  smoothly through the 3–6 px soft lens and is one from 6 px; the hero shape
  and dispersion blend in from 6 to 18 px. `rain_lens_motion_gate` is full at
  ≤1 diameter of shutter smear and closes by 1.25 diameters. At the default
  1/48 s shutter this is zero for every drop; the sanitizer now accepts
  1/2000–1/8000 s explicitly for high-shutter stills.
- **Rendering seam.** Rainline (`graphics.rs`) constructs the pass once per
  `Graphics` and calls it in `draw` after water/falls/spray, into the final
  colour target with `Load` and a `Load`ed `main_depth` (depth
  `LessEqual`, no depth write). It samples the already-resolved
  `FrameTargets.opaque` and `FrameTargets.sampled_depth`; it never samples
  the colour attachment it is writing.
- **Capture command.** `target/debug/rainline --capture-rain-lens OUTPUT_DIR`
  (also `cargo run --locked -p foreplay-player --bin rainline -- ...`) writes
  eight 1440×900 shots plus `receipt.json`: 1/48 s streak control and
  gate-closed shot, 1/2000 s hero control and hero, 1/4000 s field control and
  field, plus the zoomed macro pair. `--capture-rain-lens-cinematic OUTPUT_DIR`
  writes the 72-frame macro pull-back. The creek-eye view is aimed 32 px
  right / 60 px up from `view(5)` so hero candidate id 563 crosses a leaf/sky
  edge. The receipt records camera, time, weather, shutter, gate inputs,
  submitted instances, gated candidate list, sampled diameter/smear,
  candidate count and captured-pixel diff.

## Native proof

Evidence: [raindrop-lens/README.md](foreplay-road-tool-evidence/raindrop-lens/README.md),
full receipt and images under
[`foreplay-road-tool-evidence/raindrop-lens/`](foreplay-road-tool-evidence/raindrop-lens/).
Adapter: Apple M5 / Metal, 1440×900, fixed time 5.25 s, summer season.

- Hero candidate **id 563**: 4.03 mm, **10.63 px**, smear **1.084 diameters**
  at 1/2000 s, gate 0.74. It bends the leaf/sky edge and shows a small
  magenta/cyan fringe against the control. Local changed box is 7×11 px.
- Hero pair: **106 changed pixels** >20/765, max RGB-sum delta **316**
  ([hero.png](foreplay-road-tool-evidence/raindrop-lens/hero.png) vs
  [hero-control.png](foreplay-road-tool-evidence/raindrop-lens/hero-control.png)).
- Field pair at 1/4000 s: **68 gated candidates**, **673 changed pixels**,
  max delta **379**. The near partition is 1024 ids of the 45,600 active rain
  drops; the rest keep their normal streaks.
- Gate-closed pair at 1/48 s: **0 changed pixels** over threshold 20; CPU
  gate count 0. The residual max delta 13 is the existing whole-frame
  simulation noise between sequential stills (captures are not a single
  immutable frame). The default-vs-no-lens uniform equality is unit-tested.
- Crops: 320×240 context at (940,216) enlarged 3×, and 80×80 detail at
  (1060,297) enlarged 6×:
  [lens](foreplay-road-tool-evidence/raindrop-lens/hero-detail-lens.png) ·
  [control](foreplay-road-tool-evidence/raindrop-lens/hero-detail-control.png).

## Live macro still and cinematic pull-back

The original wide hero is only 10.63 px, which is hard to read at page scale.
The same live renderer now also produces a clear macro proof:

- `zoom.png` / `zoom-control.png` use an 18° preview FOV on the same creek
  camera, same time and same hero id 563 (presentation-only framing). The
  drop is **31.29 px**, gate 1.0, and the lens pair changes **310 pixels**
  (bbox `[1084, 324, 1115, 348]`, max RGB-sum delta 412). The enlarged
  droplet shows a circular cap, refracted leaf/edge content, a Fresnel rim and
  magenta/cyan chromatic fringe.
- `--capture-rain-lens-cinematic OUTPUT_DIR` writes **72 frames at 24 fps,
  2.96 s, 1440×900**: a 18° macro opening on the 31.29 px hero that eases the
  camera eye/target back to the vista while widening to 53°. The same id
  shrinks to 9.94 px; the gate stays 1.0. The 45,600-drop field and the hero's
  4.03 mm diameter/speed sample are unchanged. Because the near lens is a
  camera-locked preview anchor, the drop does not claim world parallax; the
  surrounding waterfall/forest camera path and rain are live Rainline frames.
  The sequence is encoded with ffmpeg as H.264 `yuv420p` plus poster and
  contact sheet.

Watch the clip: [cinematic/macro-pullback.mp4](foreplay-road-tool-evidence/raindrop-lens/cinematic/macro-pullback.mp4).
The still pair is [zoom.png](foreplay-road-tool-evidence/raindrop-lens/zoom.png) /
[zoom-control.png](foreplay-road-tool-evidence/raindrop-lens/zoom-control.png).
The enlarged [zoom-detail-lens.png](foreplay-road-tool-evidence/raindrop-lens/zoom-detail-lens.png)
/ [zoom-detail-control.png](foreplay-road-tool-evidence/raindrop-lens/zoom-detail-control.png)
pair is a 100 × 100 crop at (1050, 287), scaled 8×.
`cinematic/receipt.json` records the camera path, FOV, 24 fps, 72 frames,
shutter, candidate and gate. These are **live captures, not reference footage**.

The command was run into fresh directories. The receipt's `capture_wall_ms`
is the complete offscreen frame including CPU readback; it is not a GPU
pass timing. No GPU-timestamp claim is made.

## Verification

- `CARGO_TARGET_DIR=/tmp/fp-rain-lens-target cargo test --locked -p foreplay-render --lib precipitation -- --nocapture`
  → **13 passed, 0 failed** (the pre-existing 9 plus 4 lens tests; saved in
  [test-receipt.txt](foreplay-road-tool-evidence/raindrop-lens/test-receipt.txt)).
  Live GPU validation: rain lens **174 lit pixels**, brightest sum 454; the
  pre-existing snow validation still **415 lit pixels**, brightest sum 741.
- `CARGO_TARGET_DIR=/tmp/fp-rain-lens-target cargo check --locked -p foreplay-player --bin rainline`
  → passed (existing unrelated dead-code warnings only).
- Both new native CLI paths built and ran on Metal: `--capture-rain-lens`
  wrote the eight stills and `--capture-rain-lens-cinematic` wrote the 72-frame
  pull-back (receipt in `foreplay-road-tool-evidence/raindrop-lens/cinematic/`).
- Original `--capture-precipitation` regression: all **9 files** produced.
  Same-camera control counts stayed in the prior range: winter snow 2952,
  close snow 3157 (was 3154), detail 11933 (11937), sleet 2715 (2711),
  summer rain 7243 (7244). See
  [precipitation-regression-diff.json](foreplay-road-tool-evidence/raindrop-lens/precipitation-regression-diff.json).
  It does not contain lens fields; the whole-frame images are not byte-identical
  because the existing capture advances state and has per-run noise.
- Naga parses and validates both shader modules. The four new tests cover the
  continuous size/shutter gates, deterministic same-field candidates, a
  default-settings uniform equality, and a live wgpu lens render/readback.

## Honest limits of this slice

- **Opaque-only refraction source.** `FrameTargets.opaque` has no mips and
  omits transparent water, falls and spray. The lens pass runs after those
  effects, but samples the earlier opaque/depth snapshot. A full post-water
  resolved-colour copy (or a deliberate shared blurred copy) is the next
  seam; a lens over water does not yet refract the water in it.
- **No TAA/motion-vector integration and no DOF gate.** The gate assumes
  low/none DOF blur. Rainline's current capture has no lens motion vectors;
  if history-based TAA is enabled for this pass it must be excluded or carry
  vectors. There is no screen-space mip pyramid; blur is four linear-filter
  taps.
- **No GPU timestamp measurement.** The incremental pass cost must be
  measured in the next gate (report target ≤0.2 ms p95 at 1080p including a
  copy). Screenshot diffs are footprint evidence, not performance evidence.
- **Presentation only.** No wetness, puddle, collision, snow or gameplay mass
  changes. No splash/crown/Worthington jet, no impact coupling and no
  wet-lens camera field yet. The lens tier is capture/preview only; gameplay
  stays on the shutter-streak path.
- Flat billboard geometry; a single Naga-validated screen-space approximation
  of the Snell/magnification direction, not a traced sphere or a Houdini
  reference render.

## Next gate

1. Resolve a linear, filterable colour snapshot after transparent water/falls
   (with an explicit copy cost and depth pairing); use it for the lens.
2. Add GPU timestamp queries and compare 1/48, 1/1000, 1/2000 and 1/4000 on
   the same fixed camera. Require the gate-closed path to be pixel-identical
   to the no-lens streak path in the same immutable frame.
3. Then add the event grammar from the study (ripple → micro spark → crown
   sheet/rim/fingers) as a separate bounded presentation pool.
