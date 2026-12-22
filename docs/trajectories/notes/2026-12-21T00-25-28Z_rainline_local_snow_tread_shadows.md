# 2026-12-21T00-25-28Z_rainline_local_snow_tread_shadows

- **Timestamp:** `2026-12-21T00:25:28Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-rainline-shadow-rendering`
- **Verifier:** `PASS` via `cargo build --offline --locked -p foreplay-player --bin rainline; /tmp/foreplay_snow_shadow_verify; RAINLINE_TEST_SNOW_SHADOW=1 /tmp/rainline-local-snow-shadow-plane --capture-seasons <output>; uv run --offline --with pillow python /tmp/foreplay_snow_shadow_compare.py <output>; git diff --check` (repaired=True)

## Task
Produce local tread shadows for Rainline snow with a fixed-camera visibility comparison as part of the 601 snow proof.

## Context
Rust/wgpu, WGSL, Rainline seasonal contact terrain and existing broad scene shadow, Apple M5 Metal.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The broad shadow map cannot sample centimeter-scale tread features. A near depth map can reuse the same seasonally displaced mesh as the color and depth passes.
**Action:**
```
Add a 512-square, 4 m orthographic map with a snapped light projection, a depth pipeline restricted to local terrain/vehicle/clump casters, and an A/B toggle. Compare four samples near the receiver and use the minimum of near and broad visibility. The fixed-camera first attempt exposed stripes from sharing receiver depth across a PCF footprint. Compute the planar receiver depth independently at each of the four texels using projected world derivatives.
```
**Observation:**
```
WGSL parsed and validated through Naga, and the latest workspace native build succeeded.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Check the normal Metal renderer and keep camera, time, mesh and materials identical when comparing direct visibility.
**Action:**
```
Run `/tmp/rainline-local-snow-shadow-plane --capture-seasons <output>` using a temporary capture-only hook to record the existing boot view in both modes. Rebuild after the concurrent clump shader switched from a vec3 input to the declared vec2 noise chart.
```
**Observation:**
```
An early native snapshot failed while a separate clump tint change passed vec3 to noise(vec2). It was corrected and the shared shader validated. The first successful A/B also showed terrain shadow acne. The corrected filter uses per-texel depths, and the final capture was visually inspected. A/B found 2329 pixels at least 6 channel levels apart at [1440, 900] with the single shadow toggle.
```

## Verifier Notes
The independent snapshot added only the temporary boot A/B recorder to the shared code. The changed-pixel comparison validates render contribution and does not establish a measured GPU timing budget.
