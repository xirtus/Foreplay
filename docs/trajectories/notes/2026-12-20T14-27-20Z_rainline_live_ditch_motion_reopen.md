# 2026-12-20T14-27-20Z_rainline_live_ditch_motion_reopen

- **Timestamp:** `2026-12-20T14:27:20Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-live-authoring-and-hydrology`
- **Verifier:** `PASS` via `cargo build --offline --locked -p foreplay-player --bin rainline; cargo test --offline --locked -p foreplay-player --bin rainline; target/debug/rainline --verify-live-ditch; target/debug/rainline --capture-live-ditch; ffmpeg -v error -xerror -i <video> -f null -; git diff --check` (repaired=True)

## Task
Do the live Rainline ditch edit through Polymour, show the same camera in motion with redirected runoff, bank plants and collision, and verify protected road support and cold recook.

## Context
Foreplay Rainline fixed camera 9, Polymour localhost authoring protocol, Causeway bank, Flora ditch cover and Apple M5 Metal.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse the existing authored ditch transaction and the native fixed-camera replay infrastructure. Publish measured receiving-cell transfers with water refreshes so the outlet remains inspectable at tiny physical volumes.
**Action:**
```
Extract the common motion recorder from rock_motion.rs. Add actual RoadNeptuneReceipt to WaterRefresh, expose LiveDitch centerline and GPU draw counts, and implement --capture-live-ditch in live_replay/ditch_motion.rs and main.rs.
```
**Observation:**
```
The motion recorder captures the same camera through baseline, edit publication, later water ticks, save and cold recook. It records the received runoff and matching bank support for each frame.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the same camera projection as the native frame and keep the visual trace explicitly diagnostic.
**Action:**
```
cargo build --offline --locked -p foreplay-player --bin rainline. Replace the unavailable Vec4.xy swizzle with Vec2::new(projected.x, projected.y), then run the same build and target/debug/rainline --capture-live-ditch <output>.
```
**Observation:**
```
The initial build rejected the missing swizzle method. Corrected build passed. Movement changed Neptune receiver [36, 318] → [36, 321], 92 Flora placements and 108 bed cells. All 144 road stations had zero support change in the live edit and cold recook. Saved hydraulics, exact ditch/Flora meshes, collision, render draw buffers and subsequent runoff all matched.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Validate the visual deliverable, existing live-edit gate and source tests independently.
**Action:**
```
Run uv run --offline --with pillow /tmp/rainline_live_ditch_encode.py <output>, cargo test --offline --locked -p foreplay-player --bin rainline, and target/debug/rainline --verify-live-ditch <independent output>. Inspect the same-camera checkpoints and strictly decode the final MP4.
```
**Observation:**
```
147 native Metal frames at 24 fps encoded and decoded cleanly. Measured receiver samples were recorded again after cold recook. The existing independent replay verified stale rejection and exact original Flora restoration. 63 Rainline tests passed.
```

## Verifier Notes
Movie is an actual native Polymour protocol replay. The runoff line is a labeled diagnostic overlay derived from the authored channel geometry and native receipt.
