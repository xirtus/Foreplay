# 2026-12-16T18-34-12Z_wave37_fluid_particles_and_fpm_props

- **Timestamp:** `2026-12-16T18:34:12Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-fluid-rendering`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUST_MIN_STACK=8388608 cargo test -p foreplay-player --bin foreplay-player -- fernbank_ hyper_land hyper_audio hyper_survival_world` (repaired=True)

## Task
Wave 37: Wire live GPU indirect FluidParticlesGpu::encode_draw (8,192 particles) in Rgba16Float HDR + Depth32Float and place cooked FluidFlux .fpm boulders, boats, and lagoon palms into crates/foreplay-player/src/hyper_draw.rs (--fernbank only; --hyper untouched).

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-player, owned file: crates/foreplay-player/src/hyper_draw.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect FluidParticlesGpu::init_render_pipeline/encode_draw, FernbankWorldPropsPass::push_cooked_instance, .fpm bounds, and actual terrain.fpl elevations around the waterfall and coastal lagoon before placing assets.
**Action:**
```
read_file + python3 .fpm/terrain.fpl inspection on 132.fpm/136.fpm/140.fpm/29.fpm/102.fpm and terrain.fpl
```
**Observation:**
```
FluidFlux meshes decode to Y-up meters (RevealRock1/2 ~2.4-3.5m wide, RiverRock ~0.56m, Boat ~5.2m with waterline pivot, Palm ~15.8m). terrain.fpl has ~4.8m shelf around plunge pool [148.72, 2.5, -78.56], sandy lagoon shore at x=223..267, and deep water (-1.85m..-60m) in East Lagoon/Bay and NW harbor. vs_cooked transforms normals directly by model, requiring uniform scaling.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Wire fluid_gpu.init_render_pipeline(d, scene_format, Depth32Float) and Fernbank-specific 10-emitter set (WaterfallMist, PlungeSpray, SurfFoam, WadeSplash), encode_draw inside the translucent pass after props.upload_and_draw, and add FluidFlux waterfall boulders, bobbing Coastal Bay boats, and terrain-snapped lagoon palms in hyper_draw.rs.
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_draw.rs)
```
**Observation:**
```
CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player passed cleanly (0 warnings). Initial test run passed 102/103; newly added overlook-clearance assertion caught crest-right rock at (4.8, 35.1, -0.4) at 7.45m < 7.5m from overlook stand.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Shift crest-right rock to (4.6, 35.1, 0.1) so it frames the cascade lip tightly with 7.9m clearance from overlook stand, add explicit overlook terrace & launch spur bounds check in the unit test, and re-run verification.
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_draw.rs) && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUST_MIN_STACK=8388608 cargo test -p foreplay-player --bin foreplay-player -- fernbank_ hyper_land hyper_audio hyper_survival_world
```
**Observation:**
```
103 passed; 0 failed; 7 ignored; 163 filtered out; 0 warnings on foreplay-player binary.
```

## Verifier Notes
cargo check -p foreplay-player --bin foreplay-player succeeded with 0 errors and 0 warnings; full foreplay-player test filter passed 103/103 (7 pre-existing Hyper-mount ignored) with live Metal validation.
