# 2026-12-17T20-28-00Z_foreplay_terrain_wave3a_hydrology_vector

- **Timestamp:** `2026-12-17T20:28:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-graphics-terrain`
- **Verifier:** `PASS` via `rustc --test (wave3a_harness.rs) && clippy-driver -D warnings && cargo test -p foreplay-terrain && cargo clippy -p foreplay-terrain --tests --no-deps -- -D warnings` (repaired=True)

## Task
Implement Wave 3A (hydrology.rs S-Rivers & oxbow cutoffs, vector.rs differential Poisson-Jacobi reshaping) in MPL-2.0 crates/foreplay-terrain while keeping lib.rs/graph.rs/Cargo.toml/field.rs/noise.rs/gpu_pool.rs untouched.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-terrain (MPL-2.0, #![forbid(unsafe_code)])

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read existing foreplay-terrain modules (field.rs, graph.rs, noise.rs, gpu_pool.rs, lib.rs) and foreplay_core::pcg_biome_assemblies::RiverTerrainCarveSample to align types, licensing, and RiverTerrainCarveSample interop.
**Action:**
```
read_file(crates/foreplay-terrain/{Cargo.toml,src/{lib,field,gpu_pool,graph,noise}.rs}, crates/foreplay-core/src/pcg_biome_assemblies.rs)
```
**Observation:**
```
Verified HeightField, MaskField, validate_wgsl_naga, and all 10 fields of RiverTerrainCarveSample (carved_height, delta_height, water_surface_y, channel_depth, lateral_distance_m, spline_distance_m, bank_blend_weight, is_submerged, is_levee_bank, segment_kind).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Author hydrology.rs (SRiverConfig, D8 flow accumulation, Leopold-Maddock Q/w/D scaling, O(N) Howard & Knutson R1 integral, neck cutoffs & oxbow_loops, alluvial_history, Mobius-warped asymmetric cut-bank/point-bar carving, RIVER_FLOW_CARVE_WGSL) and vector.rs (VectorReshapeConfig, VectorMaskPolygon, VectorBlendMode, O(N) box2 low-pass detail extraction + local Poisson-Jacobi relaxation, VECTOR_POISSON_JACOBI_WGSL).
**Action:**
```
write_file(crates/foreplay-terrain/src/hydrology.rs, crates/foreplay-terrain/src/vector.rs)
```
**Observation:**
```
Initial scratch rustc --test run against prebuilt libforeplay_terrain passed 8/10 tests; 2 meander tests showed lateral displacement scale (2*w) and substep-independent smoothing needed geological step calibration.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Calibrate Howard & Knutson migration step scale to 6*w with substep-invariant smoothing (0.04 / substeps) and 75-step oxbow cutoff test; add phase-lag, flow-accumulation, concave L-polygon, and serde tests; verify via rustc --test and clippy-driver.
**Action:**
```
edit_file(hydrology.rs, vector.rs) && rustc --test && clippy-driver --test/--crate-type lib
```
**Observation:**
```
12/12 Wave 3A unit tests passed; clippy-driver flagged 2 lints (type_complexity on compute_planform_kinematics 5-tuple in hydrology.rs and needless_range_loop in vector.rs).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Replace 5-tuple with PlanformKinematics struct in hydrology.rs and enumerate dst_row in vector.rs; re-run rustc --test, clippy-driver (test + lib with -D warnings), cargo test -p foreplay-terrain, and cargo clippy -p foreplay-terrain --tests --no-deps -- -D warnings.
**Action:**
```
edit_file(hydrology.rs, vector.rs) && rustc --test && clippy-driver && cargo test -p foreplay-terrain && cargo clippy -p foreplay-terrain --tests --no-deps -- -D warnings
```
**Observation:**
```
12/12 Wave 3A tests passed with 0 clippy-driver warnings (test & lib); cargo test -p foreplay-terrain passed 17/17 existing tests; cargo clippy exited 0 with 0 warnings; zero shared files modified.
```

## Verifier Notes
12/12 Wave 3A tests passed (hydrology x7, vector x5) with 0 clippy warnings; existing foreplay-terrain crate tests passed 17/17 with 0 clippy warnings; lib.rs and graph.rs left untouched per file-disjointness.
