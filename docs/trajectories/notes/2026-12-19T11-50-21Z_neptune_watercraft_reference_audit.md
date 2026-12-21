# 2026-12-19T11-50-21Z_neptune_watercraft_reference_audit

- **Timestamp:** `2026-12-19T11:50:21Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-watercraft-research`
- **Verifier:** `PASS` via `node --test test/phase12-ocean-dx.test.mjs; cargo test --lib buoyancy::tests:: -- --nocapture; cargo test --lib shorebreak::tests:: -- --test-threads=1; cargo run --example shorebreak_showcase -- --capture-dir /tmp/neptune-watercraft-audit.MmOM7z/captures` (repaired=False)

## Task
Compare Gelatin, gelatin-native and standalone Neptune with Foreplay's current water and identify improvements for better boat and jet-ski missions than GTA VI.

## Context
fp-engine working tree, chiefly foreplay-player's Fernbank Island and foreplay-physics. This was a source and upstream runtime audit. External source reads and builds ran in temporary checkouts.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Trace the actual player path alongside the dependency pin to establish which water systems the boat uses.
**Action:**
```
rg -n 'name = "neptune"|neptune\?tag' Cargo.lock; rg -n 'neptune' crates/foreplay-player/Cargo.toml; sed -n '722,799p' crates/foreplay-player/src/bin/fernbank_island/gameplay.rs; nl -ba crates/foreplay-player/src/bin/fernbank_island/world_gen.rs | sed -n '513,557p'
```
**Observation:**
```
foreplay-player pins v0.3.0 at 0d57c00959f6259fcd6a71a59f65233d08a516ee, requesting vapor without default features. Fernbank's five-pontoon boat samples three analytic ocean swells and a cove crest from IslandWorld, applies direct thrust and yaw, damps lateral velocity and blends attitude toward the local surface normal. The separately rendered surf barrel is built from PerfectWaveField. The FluidFlux demo already consumes concentric body ripple impulses.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Identify ocean shading techniques and the native validation workflow in the two Gelatin repos.
**Action:**
```
git rev-parse HEAD; rg -n 'readbackHeights|cs_lean_mips|bakeShoreBathymetryData' src/gpu/ocean-ifft.mjs; read gelatin-native/scripts/extract-shaders.mjs and the native README
```
**Observation:**
```
Gelatin 1deac156b409c415e94e2639f9a34c901bdee1ae uses LEAN second-moment slope mips, bathymetry baking, lacy foam and depth-aware optics. Its height helper copies all displacement cascades before CPU interpolation. Gelatin Native 01f8bf78825191425ae13064f20504ba9b6e68fa extracts canonical WGSL including the water shader and tests modules and pipeline contracts in Naga. No powered jet-ski controller surfaced in the linked demo sources.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Check the author's separate water demo for a smaller rendering-to-physics query and for its actual vehicle scope.
**Action:**
```
git clone --quiet --depth 1 https://github.com/IanCadle/Ultra-Water /tmp/neptune-watercraft-audit.MmOM7z/ultra-water; sed -n '1,210p' src/water/WaterQuery.js; rg -n 'boat|buoyan|last|query|accumulator|SUBSTEP' src/scene/floaters.js
```
**Observation:**
```
Ultra-Water 30ea65ecb0a66b137aa200d099965634bdd84d51 runs shared rendered-surface GLSL in a 512x1 asynchronous query target and integrates passive bodies, including a boat, with local drag and up to 240 Hz substeps. Query comments describe a 1–3 frame lag. README lists wake trails and true overhanging tubes as absent. The exact jet-ski clip remained unidentified.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Check which features come from the newer Neptune tag and how its cutback capture is generated.
**Action:**
```
git fetch --quiet --depth 1 origin tag v0.3.0; git show -s --format='%h %s' 'v0.4.1^{}'; git diff --stat v0.3.0 HEAD; git grep -n -E 'cfg\(feature = "(ocean|world|swe)"\)|pub mod (water|world|shorebreak)' v0.3.0 -- src/lib.rs; nl -ba examples/shorebreak_showcase.rs | sed -n '235,292p'
```
**Observation:**
```
v0.4.1 resolves to a8d759bb7ceeaa0e9030aa8fdf2f3810c4cca850 with Cargo package version 0.4.0. Upstream adds a planing surfboard model, tube interaction and carve telemetry, ocean-to-breaker swell synchronization, and a directional wake injection hook. The example's cutback uses a scripted eight-point arc. Shorebreak is gated by ocean on the v0.3.0 pin.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Run focused upstream tests and render the cutback to verify what the source audit can support.
**Action:**
```
node --test test/phase12-ocean-dx.test.mjs; cargo test --lib buoyancy::tests:: -- --nocapture; cargo test --lib shorebreak::tests:: -- --test-threads=1; cargo run --example shorebreak_showcase -- --capture-dir /tmp/neptune-watercraft-audit.MmOM7z/captures
```
**Observation:**
```
Gelatin's Node suite passed 14/14 with a fake WebGPU device. Neptune's buoyancy suite passed 10/10 and its shorebreak suite passed 8/8, including headless GPU smoke. The showcase rendered four 1440x810 PNGs. Its debug timings surround a blocking render call and were not used as a comparative benchmark. The cutback PNG showed the breaker, whitewater, mist and reflected shoreline without a visible powered craft.
```

## Verifier Notes
All commands passed in their respective upstream checkouts. The audit did not execute live Fernbank gameplay or measure GTA VI handling. Suggested milestone for Fernbank: align rendered and authoritative water on a simulation tick, then add a jet ski and speedboat with distinct planing and landing behavior. Feed impact- and thrust-derived wakes into both the water renderer and nearby craft queries. Prove it on a harbor-to-reef route with repeatable inputs, probe-to-surface error, wake-crossing response, frame-time percentiles, and blind handling playtests. Use the water optics and profiling techniques in Gelatin and Ultra-Water as matched-scene experiments.
