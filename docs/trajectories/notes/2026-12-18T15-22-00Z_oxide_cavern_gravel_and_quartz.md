# 2026-12-18T15-22-00Z_oxide_cavern_gravel_and_quartz

- **Timestamp:** `2026-12-18T15:22:00Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-game-engine-asset-swap`
- **Verifier:** `PASS` via `rustc --edition=2024 --test /tmp/oxide-cavern-dressing-check.rs -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib --extern serde=target/debug/deps/libserde-ab1fc51913e68a6e.rlib -o /tmp/oxide-cavern-dressing-check && /tmp/oxide-cavern-dressing-check --nocapture` (repaired=True)

## Task
Add original physically grounded pebble and cyan crystal dressing to Oxide Starter Cavern for the Foreplay showcase. Preserve gameplay collision and authoring slots, render review at concept image resolution, identify remaining realism gaps.

## Context
fp-engine, foreplay-player, oxide_mst_view. This is an asset pass on the cloned island art map. Oxide gameplay, save persistence, authored placements and mounted collision are independent.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The current cave and concept show specific missing details that can be isolated in the local art map without changing the playable shell. The rendered floor already has an analytic elevation field suitable for anchoring decorations.
**Action:**
```
Read rock.rs and scene_art.rs, inspect the 960 × 540 baseline and 1792 × 1008 concept, and query the mounted world.json for existing workshop fixtures and light positions.
```
**Observation:**
```
The shell already renders separate floor and wall materials. The scene only had four pebble patches at a fixed elevation and did not contain modeled cyan crystal clusters.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Reuse the floor elevation for embedded gravel and a deterministic jittered distribution for clast drifts. Derive per-pixel stone height, normal, and contact darkening together from a periodic seeded cell field.
**Action:**
```
Add rock_detail.rs, wire art-only gravel, quartz and three local lamps through scene_art::prepare, extract the unchanged floor formula in rock.rs, update the art smoke to check both mesh instances, and set its capture mode to 1792 × 1008.
```
**Observation:**
```
The new mesh and lighting are added only to the island art copy. The old procedural shell and Native MST collision inputs keep their original positions and identity.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Test the actual generators with matched local Rust dependencies before the heavier render test. The cristal clearance threshold must remain below the probe offset above the floor.
**Action:**
```
rustc --edition=2024 --test /tmp/oxide-cavern-dressing-check.rs -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib --extern serde=target/debug/deps/libserde-ab1fc51913e68a6e.rlib -o /tmp/oxide-cavern-dressing-check && /tmp/oxide-cavern-dressing-check --nocapture
```
**Observation:**
```
An initial build found a fractional exponent sent to powi and mismatched locally cached Serde feature builds. After using powf and the matching dependencies, the initial geometry run showed one material section because the crystal sample height was below its SDF threshold.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** The final clearance threshold evaluates above each quartz root against the same cave field that generated the shell. Keep finite, nondegenerate terrain-bounded detail and an explicit triangle cap.
**Action:**
```
Move the crystal air-space sample to floor + 0.62 m, then run the same standalone test and rustfmt check.
```
**Observation:**
```
13 passed. The original shell still measures 97,156 triangles. Detail measured 3,199 pebbles, 51 crystals, 90,490 triangles, two material sections, and zero added collision triangles.
```

## Verifier Notes
Direct standalone generator and SDF tests. The parent task runs full Metal renderer validation independently.
