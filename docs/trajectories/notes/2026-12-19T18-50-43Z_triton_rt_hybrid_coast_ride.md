# 2026-12-19T18-50-43Z_triton_rt_hybrid_coast_ride

- **Timestamp:** `2026-12-19T18:50:43Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-wgpu-coastal-water`
- **Verifier:** `PASS` via `WGPU_BACKEND=metal cargo test --locked -p foreplay-ultrawater -- --test-threads=1` (repaired=False)

## Task
Preserve Triton's choppy shore waves and jet-ski ride in the Triton RT integration, with Neptune's clearer water and simulated waterfall.

## Context
Standalone foreplay-ultrawater benchmark, Foreplay PR #19 source 2dd8be1, Apple M5 Metal, Neptune workspace pin 33c80a9. Changes are isolated on the reference stack.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Keep one wave surface and hull query for the ride. Use native Triton shading for the surface geometry and mix in the chosen optics in the same render path.
**Action:**
```
Delegate the native hardware ray pipeline, Neptune-inspired clarity parameters, and fixed-input ride replay, all from 2dd8be1.
```
**Observation:**
```
Produced independent commits 753c3e8, 9406a87, and 266eb79. The shared ray scene kept the existing 264,024 static triangles. The hybrid reused native FFT, coastal memory, procedural foam, curl and hull water query.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Stop the Live coast from depending on optional photo materials in the matched condition. Use the built-in foam textures in the existing coils and wake path.
**Action:**
```
Cherry-pick ray, clarity and replay adapters and expose --ocean triton-rt, --live-coast and --jet-ski-replay with independent --clarity and --falls options.
```
**Observation:**
```
Resolved a cherry-pick conflict in app/mod.rs by retaining both module declarations. The native RT gate passed on Metal in Live and Src. The procedural Live receipt found 57 coastal pixels changed by ray optics and 26 changed by disabling the curl in a 256×144 Beach walk frame.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Replay manual controls through normal input with a completed water query between frames so rendering cost cannot alter the ride simulation.
**Action:**
```
ultra_water --ocean triton|triton-rt --live-coast --jet-ski-replay --width 640 --height 360 --warmup 30 --frames 150 --bench-json <path>; compare complete jet_ski_replay JSON entries.
```
**Observation:**
```
Hybrid and raster telemetry matched exactly over 179 steps, including 42.5756 m traveled, 14.8 m/s peak, both turns, 106 wet-wake steps, 179 spray steps, and 1.8744 m of hull-water variation.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Measure the integrated coast at the same resolution, with identical fallback resources for the native pair and a pure Neptune RT control.
**Action:**
```
python3 crates/foreplay-ultrawater/tools/compare-water.py --binary /tmp/codex-foreplay-water-target/debug/ultra_water --workdir <triton worktree> --out <triton-rt-hybrid evidence> --case ocean --case breakers --case pier --case falls --case ride --variant triton --variant neptune-rt --variant triton-rt --repeats 2 --width 960 --height 540 --warmup 30 --frames 150
```
**Observation:**
```
All 26 captures passed. Both 179-step pairs returned bit-identical telemetry. Hybrid GPU medians were 1.49 ms open ocean, 4.74 breakers, 5.35 pier dive, 4.98 falls and 6.09 jet ski. The exact same Live coast parameter selected the procedural fallback on paired raster/RT runs.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Publish the verified reference work while keeping prior modes available for matched checks.
**Action:**
```
cargo test --locked -p foreplay-ultrawater -- --test-threads=1; fpkit scan --write --strict; push c53ac8c to codex/triton-water-ab and post the results to Foreplay PR #4
```
**Observation:**
```
96 tests passed. The catalog checked 66 plugins with zero errors. PR #19 tracks c53ac8c on the reference base; receipt https://github.com/xirtus/Foreplay/pull/4#issuecomment-7872825780.
```

## Verifier Notes
96 Metal tests passed at final source; 26 matched GPU captures and strict catalog scan passed.
