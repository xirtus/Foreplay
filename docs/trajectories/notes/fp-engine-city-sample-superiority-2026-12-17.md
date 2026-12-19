# fp-engine-city-sample-superiority-2026-12-17

- **Timestamp:** `2026-12-17T19:16:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust_game_engine`
- **Verifier:** `PASS` via `cargo_test_and_clippy` (repaired=False)

## Task
Design and implement a pure-Rust Houdini City Sample 4 km x 4 km procedural metropolis generator, 64-byte packed primitive instancing layout, and head-to-head UE5 City Sample superiority benchmark + report.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected foreplay-core lib.rs (city_sample_benchmark already declared), city-sample evidence docs, nanite_frame_graph::GpuPackedInstance (64 B affine 3x4 + meta[4]), and nanite_cluster_codec (12 B/vert + 3 B/tri). Designed 4-tier MetropolisRoadNetwork, 5-zoning ProceduralBuildingGrammar, botanical streetscape placement, and CPU frustum-cull benchmark.
**Action:**
```
Write crates/foreplay-core/src/city_sample_benchmark.rs and run cargo test -p foreplay-core -- city_sample_benchmark --nocapture
```
**Observation:**
```
4 passed, 1 failed: virtual expanded parts was 4,974,656 (< 8,000,000 gate) on 30x30 blocks with single-instance tiers (11.73 ms cook, 6,608 buildings).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Upgraded 4 km preset to 32x32 blocks and emitted unstretched 4-floor modular facade band packed instances so window proportions stay physically accurate while exceeding UE5's 7,000 buildings and 8,000,000 instanced assets.
**Action:**
```
Edit city_sample_benchmark.rs and re-run cargo test + cargo clippy, then write docs/ports/nanite-houdini-architecture/03_city_sample_superiority_report.md.
```
**Observation:**
```
5 passed; 0 failed (15.69 ms debug cook, 7,522 buildings, 398.6 km roads, 528.0 km sidewalks, 8,022,124 virtual parts, 11.15B virtual tris, 0.642 GB 4K VRAM, 14.19 M inst/s CPU cull); cargo clippy reported 0 warnings.
```
