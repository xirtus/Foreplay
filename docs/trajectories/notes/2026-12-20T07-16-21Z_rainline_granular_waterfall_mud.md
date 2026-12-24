# 2026-12-20T07-16-21Z_rainline_granular_waterfall_mud

- **Timestamp:** `2026-12-20T07:16:21Z`
- **Teacher:** `openai/GPT-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-native-particle-rendering`
- **Verifier:** `PASS` via `Focused Rainline tests, native Metal capture, previous crossing and wiper receipt equality, per-frame visible fragments, and complete H.264/AAC decode` (repaired=False)

## Task
Use the Rainline waterfall as a reference for granular mud breakup. Replace the smooth airborne fans with thousands of clods and droplets while preserving the same Kotor Chevy deep-bog crossing, coating, runoff and wiper lines.

## Context
Foreplay Rainline native player, wheel-driven mud collision carriers, Neptune waterfall streaks and mist, Kotor K10703 and native Metal capture.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use separate spray sizes and optical responses as in the native waterfall. Keep the wheel contact, collision and body-deposition replay deterministic.
**Action:**
```
Read Rainline graphics.rs around FluidSprayVolume construction and waterfall emitter parameters. Inspect mud_spray::Particle::append_splat and the surface 66 fragment shader.
```
**Observation:**
```
The waterfall uses droplet streaks and a separate mist volume. The mud render previously rasterized each broad collision carrier as a single transparent ellipse.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Resolve each collision carrier into stable three-dimensional grains for rendering. Share the carrier’s swept impact instead of simulating extra mud mass.
**Action:**
```
Add mud_spray/breakup.rs, replace macro sheet quads with view-culled clods, drops and mist, and add separate lighting for wet clods and translucent droplets. Count fragments in truck_frame and all cinematic take receipts.
```
**Observation:**
```
The strongest submitted head-on frame held 5078 clods, 17363 droplets, and 4044 mist fragments.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Exercise the old shallow and deep tests, then compare the new film against the last delivered crossing and decode the complete audio and video streams.
**Action:**
```
cargo test --offline --locked -j 2 -p foreplay-player --bin rainline -- mud_ rainline_environment_shader_is_valid --nocapture; target/debug/rainline --capture-mud-splats /Users/xmacbookm5/.codex/visualizations/2026/12/19/01a2901d-1e7c-7fc2-a881-da8d82ef3ac4/rainline-granular-mud; python3 /tmp/verify-rainline-granular.py /Users/xmacbookm5/.codex/visualizations/2026/12/19/01a2901d-1e7c-7fc2-a881-da8d82ef3ac4/rainline-granular-mud /Users/xmacbookm5/.codex/visualizations/2026/12/19/01a2901d-1e7c-7fc2-a881-da8d82ef3ac4/rainline-deep-mud-final
```
**Observation:**
```
test result: ok. 25 passed; 0 failed; 0 ignored; 0 measured; 38 filtered out; finished in 8.96s
One continuous crossing. 299 frames, 12.46 s, 1600x900 H.264 and stereo AAC decoded.
Reached station 31.90 after 0.720 m water contact and climbed 2.25 m from the low point.
Bilateral fan: 4.97 m above launch, at least 281 active splats per side above 2.1 m at peak.
Tread mud peaked at 25.3 mm and retained 24.9 mm after the climb. 13301 thick coat voxels and 425 landed clod impacts.
Wipers removed 18994 deposited mud units in the cab cut.
Same crossing, tire retention, impact counts and wiper results as the reference replay.
Peak head-on frame: 5,078 individual clods, 17,363 droplets and 4,044 mist fragments. 26,485 submitted fragments.
Head-on still: 4,518 clods, 15,447 droplets and 3,596 mist fragments.
```

## Verifier Notes
One continuous crossing. 299 frames, 12.46 s, 1600x900 H.264 and stereo AAC decoded.
Reached station 31.90 after 0.720 m water contact and climbed 2.25 m from the low point.
Bilateral fan: 4.97 m above launch, at least 281 active splats per side above 2.1 m at peak.
Tread mud peaked at 25.3 mm and retained 24.9 mm after the climb. 13301 thick coat voxels and 425 landed clod impacts.
Wipers removed 18994 deposited mud units in the cab cut.
Same crossing, tire retention, impact counts and wiper results as the reference replay.
Peak head-on frame: 5,078 individual clods, 17,363 droplets and 4,044 mist fragments. 26,485 submitted fragments.
Head-on still: 4,518 clods, 15,447 droplets and 3,596 mist fragments.
