# 2026-12-17T12-03-30Z_fluidflux_ue59_ac3_upgrade

- **Timestamp:** `2026-12-17T12:03:30Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-water-simulation`
- **Verifier:** `PASS` via `cargo test -p foreplay-player --bin fluid_flux_v2 && cargo check -p foreplay-player --bin fluid_flux_v2` (repaired=True)

## Task
Upgrade crates/foreplay-player/src/bin/fluid_flux_v2.rs with exact UE 5.9 M_FluxSurfaceOver.vs.hlsl, MI_WaterfallOver, CP_RiverGrey_01, NormalHeight smoothing, continuous non-aliased flow advection, Suprasurfer AC3 Worley+fbm foam and 0.12m parallax bubble plume, water-flow-aware TAA, live unsteady waterfall surge, continuous CoastlineCurlGpu stepping, and interactive emitter/rock-collider parity.

## Context
Repo: fp-engine, Crate: foreplay-player, Bin: fluid_flux_v2.rs, Backend: wgpu Metal

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect FluxExactModifier, FluxNormalMapGpu, CoastlineCurlGpu, and FluidRockLedgeCollider APIs so NormalHeight can be preserved in a dedicated Rgba32Float nh_out texture without breaking FluxNormalMapGpu or fs_terrain, and determine continuous GPU curl and rock-ledge wiring.
**Action:**
```
read_file(fluid_flux_exact_gpu.rs, fluid_flux_gpu.rs, fluid_particles_gpu.rs, fluid_flux_v2.rs)
```
**Observation:**
```
FluxNormalMapGpu reads depth from state_out.g and height from state_out.r + state_out.g; M_HeightWetUpdate stores smoothed NormalHeight in wet_state.x relative to state_wet_height_offset; derive_rock_ledges_from_emitters relies on WaterfallSheetStream/LedgeImpact emitters which InteractiveApp::load_preset had stripped.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add nh_out (Rgba32Float) to FLUX_BLIT_WGSL, preserve M_HeightWetUpdate NormalHeight and 5-tap max depth, implement flow-aware TAA in TAA_RESOLVE_WGSL using pre-water depth + flux_state speed/variance, and extract shared helpers (LiveCoastlineCurl, prepare_frame_modifiers, init_preset_particles_and_flip, create_flux_output_targets) so capture and interactive share exact behavior.
**Action:**
```
edit_file(crates/foreplay-player/src/bin/fluid_flux_v2.rs) across constants, FLUX_BLIT_WGSL, TAA_RESOLVE_WGSL, TaaState, FluxDomainSetup, and shared helpers
```
**Observation:**
```
Shared helpers and WGSL compute/reprojection stages updated cleanly without duplicating bind group or emitter code.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Upgrade SCENE_V2_WGSL vs_water and fs_water: wire NormalHeight central-diff normals, outward XY cliff push (M_FluxSurfaceOver.vs.hlsl), runtime quiet-NaN 5-tap max_depth discard, 3D DetailWave billows (0.33m/12m/-0.20), bounded staggered + continuous arc-length flow (1.5-4.5 m/s), MI_WaterfallOver + CP_RiverGrey_01 optics, Suprasurfer AC3 110m/17m/3.6812m Worley+fbm lace + 0.12m parallax bubble plume, respecting StateFoamScale=0.0 on upper chutes.
**Action:**
```
edit_file(crates/foreplay-player/src/bin/fluid_flux_v2.rs) across SCENE_V2_WGSL, capture_all_presets, InteractiveApp, and unit tests
```
**Observation:**
```
First cargo test failed compilation only inside test on WaterfallCliffSite::from_scene_defaults(); all production shaders and code compiled cleanly with 0 warnings.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Fix test fixture to use Preset::Waterfall.domain_spec(), align unsteady surge timestamps to peak/trough phase (0.70s vs 2.20s), and add GPU compute pipeline + TaaState validation on Metal.
**Action:**
```
edit_file(crates/foreplay-player/src/bin/fluid_flux_v2.rs) && cargo test -p foreplay-player --bin fluid_flux_v2 && cargo check -p foreplay-player --bin fluid_flux_v2
```
**Observation:**
```
27 passed; 0 failed (finished in 4.53s) and cargo check finished with 0 errors and 0 warnings.
```

## Verifier Notes
27/27 tests pass (including Metal WGSL shader compilation, cs_blit compute pipeline, and TaaState pipeline validation); 0 compiler warnings/errors.
