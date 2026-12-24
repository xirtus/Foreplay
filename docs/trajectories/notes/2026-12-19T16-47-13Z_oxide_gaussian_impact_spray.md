# 2026-12-19T16-47-13Z_oxide_gaussian_impact_spray

- **Timestamp:** `2026-12-19T16:47:13Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-gameplay-rendering`
- **Verifier:** `PASS` via `cargo test -p foreplay-player --bin foreplay-player oxide_impact_spray --locked -- --nocapture` (repaired=False)

## Task
Extend scene-space Gaussian spray beyond waterfalls with an opt-in, physics-triggered impact splash in native Oxide.

## Context
Use real 120 Hz avatar movement and Neptune's water receiver. Preserve existing splash effects and use GaussianSprayPass with the scene depth, sun and shadow rather than a view overlay.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the solver's pre-damping Splash event on the existing transition into swimming. This distinguishes physical falls from continuous surface effects.
**Action:**
```
Read avatar.rs, OxideSim::step, Neptune's local water sampler and GaussianSprayPass. Forward the splash speed through MovementEvents.
```
**Observation:**
```
The solver emits Splash at real swim entry. Existing step, swim and fishing VFX remain independent; the new effect is disabled by default.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Bound source energy, emission count, and lifetime and keep the renderer's depth and lighting authoritative.
**Action:**
```
Add oxide_mst_view/impact_spray.rs, the local Impact Spray Rainbow setting, the native swim-entry hook and a late HDR pass before grade.
```
**Observation:**
```
A 5 m/s minimum entry with at least 1.35 m water depth emits at most 72 analytic packets. The transient expires at 1.15 s and uses the main depth, directional sun, and shadow map.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify trigger, expiry, and a native mounted comparison as separate controls.
**Action:**
```
cargo test -p foreplay-player --bin foreplay-player oxide_impact_spray --locked -- --nocapture
```
**Observation:**
```
Both passed. Low-energy, disabled, and dry cases produced no burst. Deep-water drop from 5 m above the Tidewater Pier surface hit at (-50, 0.6, 109); enabling the spray changed 8,938 pixels by at least five RGB levels in the fixed 480×270 view.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use matched render outputs and their absolute difference to show the observed effect without asserting a resolved impact rainbow.
**Action:**
```
Run the mounted binary test with OXIDE_MST_CAPTURE_DIR=/tmp/fp-oxide-impact-spray-capture and assemble oxide-impact-spray.png from both PNGs and their per-pixel maximum RGB difference.
```
**Observation:**
```
The capture rerun showed 8,934 changed pixels, localized around the swimmer. The 1024×286 report image demonstrates visible spray. A distinct rainbow arc is not resolved in these shots.
```

## Verifier Notes
2 passed, including the mounted Apple Metal render. The fixed-capture artifact is a measured spray comparison.
