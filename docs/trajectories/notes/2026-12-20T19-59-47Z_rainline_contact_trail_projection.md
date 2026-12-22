# 2026-12-20T19-59-47Z_rainline_contact_trail_projection

- **Timestamp:** `2026-12-20T19:59:47Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-rendering`
- **Verifier:** `PASS` via `rustc --edition 2024 --test /tmp/rainline-contact-trail-projection-proof.rs with cached Bevy rlib, then /tmp/rainline-contact-trail-projection-proof --nocapture` (repaired=False)

## Task
Render committed Rainline 601 footprints, rut rims, skid scouring and collected water in matched native review frames.

## Context
Rainline contact_trail/render.rs, graphics.rs, environment.wgsl and mud_trail.rs in the Foreplay player.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse Rainline's existing soil chart, MatSynth atlases and transparent sediment-water pass. Replace the covered terrain in the test rectangle so the signed field can lower the visible ground. Share the identical camera and frame time across the four state comparisons.
**Action:**
```
Add bounded dense ground and water projection, clip the original patch, and expose the native graphics draw inputs. Bind the recorded 601 pose to its fresh-mark stage.
```
**Observation:**
```
Renderer source uses existing soil surface 60, wet surface 61 and mounted RainGame 601. The render profile samples the same support ID and checkpoint-backed data as the drive.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** A focused clipping check can exercise the actual triangle code without waiting for the full player build slot. Use a sloping plane to check both area and interpolation across new boundaries.
**Action:**
```
Extract the current renderer clip functions and vertex definitions, then run rustc --edition 2024 --test /tmp/rainline-contact-trail-projection-proof.rs -L dependency=target/debug/deps with cached bevy_math, then /tmp/rainline-contact-trail-projection-proof --nocapture.
```
**Observation:**
```
1 passed, 0 failed. The test retains exactly 3 m² outside the replacement square and validates the original grade at every emitted vertex.
```

## Verifier Notes
This gate checks CPU geometry clipping. Native Metal capture and the matching-frame pixel comparison are tracked separately.
