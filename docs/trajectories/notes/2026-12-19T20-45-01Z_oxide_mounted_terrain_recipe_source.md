# 2026-12-19T20-45-01Z_oxide_mounted_terrain_recipe_source

- **Timestamp:** `2026-12-19T20:45:01Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-native-terrain`
- **Verifier:** `PASS` via `CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player mounted_oxide_terrain_source_preserves_real_shore_and_601_support -- --nocapture` (repaired=True)

## Task
Use the mounted Oxide Timber Camp level as an actual source tile for the terrain recipe benchmark and report terrain, rendered surface, and separate placed support.

## Context
fp-engine native foreplay-player on macOS, mounted Emerald Reach Island. Keep the existing scene, road and Neptune water unmodified.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read the same mounted collision heightfield used to upload the native visible terrain. Retain the road refinement spacing and measure ordinary coarse render interpolation separately.
**Action:**
```
Read OxideCollisionWorld and Heightfield::sample_height/build_mesh. Add --oxide-export-terrain plus terrain_source.rs. Use an aligned 465×465 grid and exact 145×129 row-and-column meadow crop.
```
**Observation:**
```
The mounted source is terrain-only. The same renderer and support use refined road triangles but the non-road native base surface uses coarse triangles in rendering and bilinear collision samples.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use a physically measured raised wood foundation as the separate placed-support witness after the shore rock placement anchor lacked a higher collision surface.
**Action:**
```
CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player mounted_oxide_terrain_source_preserves_real_shore_and_601_support -- --nocapture
```
**Observation:**
```
Initial witness assertion failed at the shoreline rock anchor, where combined collision equaled the terrain. The raised farm foundation showed Wood support 0.89738655 m above terrain; both meadow points showed Grass and exact terrain/render/collision/source equality.
```

### Turn 3
**Action:**
```
CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player mounted_oxide_terrain_source_preserves_real_shore_and_601_support -- --nocapture
```
**Observation:**
```
1 passed. Across 26,912 off-knot samples, maximum source error against native terrain support was 0.0020583272 m. The 9,384 refined-road samples were within 0.00003051758 m. Maximum against native visible terrain was 0.12498951 m outside the refined road.
```

### Turn 4
**Action:**
```
CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo run --offline --locked -p foreplay-player --bin foreplay-player -- --oxide-export-terrain /tmp/foreplay-oxide-mounted-terrain
```
**Observation:**
```
Exit 0. Independently read the produced JSON and counted OBJ records: 216,225 source samples, 430,592 OBJ triangles, 18,705 crop samples exactly matching the corresponding full rows and a 0.6 m mounted water level.
```

## Verifier Notes
Native mount test passed after the final edit and production export exited 0. The recipe roundtrip and any returned runtime edits are separate integration work.
