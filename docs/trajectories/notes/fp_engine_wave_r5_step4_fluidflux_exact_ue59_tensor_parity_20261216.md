# fp_engine_wave_r5_step4_fluidflux_exact_ue59_tensor_parity_20261216

- **Timestamp:** `2026-12-16T22:28:00Z`
- **Teacher:** `google-deepmind/antigravity-gemini` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `gpu_physics_fluid_simulation`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --release -p foreplay-render -- fluid_flux_exact_gpu nanite_cluster_gpu fluid_flux_gpu fluid_flip_gpu fluid_particles_gpu && python3 scripts/check_gaps.py` (repaired=False)

## Task
Execute Step 4 of the exact UE 5.9 FluidFlux extraction plan: translate flattened UE 5.9 ShaderDebugInfo HLSL kernels (M_ShallowIntegrateHeight, M_FluxModifierSource/Wave/Force/Whirlpool, M_ShallowIntegrateVelocity, M_HeightWetUpdate) verbatim into MPL-2.0 Rust/WGSL (FluidFluxExactGpu), verify cell-level float32 numeric parity on Apple Silicon Metal against UE 5.9 RenderTarget tensors across FluxWaterfallMap, FluxRiverDynamicMap, and FluxBeachMap, and wire live into fluid_flux_v2.rs.

## Context
Foreplay Engine (fp-engine), crates/foreplay-render (MPL-2.0) and crates/foreplay-player on Apple Silicon Metal via wgpu 30. Companion agent completed Steps 1-3 exporting 60 flattened UE 5.9 HLSL kernels, 519 .t3d graphs, 16 decompiled Blueprints, and live UE 5.9 Metal float32 RenderTarget tensors at iter=[0,1,10,60,120].

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Verified every preshader buffer slot of M_ShallowIntegrateVelocity.hlsl, M_ShallowIntegrateHeight.hlsl, and M_HeightWetUpdate.hlsl directly against UE 5.9 .f32/.exr tensors in stdlib Python before writing WGSL to eliminate all guesswork. Discovered three critical exact constants from tensor diffs: (1) MF_FluxRemoveFluid upwind dry-wall threshold Preshader[1].w is 1.0e-6 (not 1e-3, which caused 0.10-2.33 error on shallow fronts), (2) AccelerationLimit is not multiplied by dt, (3) M_HeightWetUpdate 5-tap blur of Previous samples the 4 diagonal neighbors ((-1,-1),(1,-1),(-1,1),(1,1)) + center (not cardinal neighbors) and Preshader[7].w is 1.0 / BorderBlend = 0.5.
**Action:**
```
Python stdlib tensor verification against port_mounts/oracle-runs/ue59-fluidflux/exports/tensors/{FluxWaterfallMap,FluxRiverDynamicMap,FluxBeachMap}/*.f32 and *.exr
```
**Observation:**
```
Exact float32 parity confirmed in Python: M_ShallowIntegrateVelocity L_inf <= 6.4e-7 across all 3 maps (iter_0001 and iter_0120), M_ShallowIntegrateHeight untouched foam error = 0.000e+00 across 350k cells, M_HeightWetUpdate L_inf = 4.29e-4 cm on 6150 cm span (< 7e-8 relative).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Created dedicated MPL-2.0 module crates/foreplay-render/src/fluid_flux_exact_gpu.rs using storage buffers with explicit IEEE-754 clamp-to-edge bilinear interpolation (portable across all adapters without requiring FLOAT32_FILTERABLE) and 4 verbatim WGSL compute kernels (cs_shallow_integrate_height, cs_apply_modifiers, cs_shallow_integrate_velocity, cs_height_wet_update). Repaired 3 wgpu 30 API typos (RenderHardwareError::Execution, get_mapped_range().expect, RequestAdapterOptions::default) and WGSL reserved keyword 'meta' -> 'flags_time'. Also added Additive RGB stamp mode alongside AlphaComposite Fill so FluxRiverDynamicMap's negative-height drain modifier (-7.544 cm) replays 1:1 across 120 cumulative nonlinear iterations.
**Action:**
```
Write crates/foreplay-render/src/fluid_flux_exact_gpu.rs, export in lib.rs, and run CARGO_INCREMENTAL=0 cargo test --release -p foreplay-render -- fluid_flux_exact_gpu --nocapture
```
**Observation:**
```
4/4 live Metal tensor parity tests PASS in 0.25s: 12/12 velocity checkpoints across all 3 UE 5.9 maps hit L_inf <= 4.77e-7, M_HeightWetUpdate hits L_inf = 4.88e-4 cm (RMSE 4.42e-5 cm), 120-step cumulative nonlinear rollout on FluxRiverDynamicMap hits RMSE = 0.0168 cm height / 1.24e-4 velocity in 43.74 ms (0.365 ms/iter), and 1024x256 waterfall runs at 0.510 ms/iter.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Wired FluidFluxExactGpu live into both batch and interactive modes of crates/foreplay-player/src/bin/fluid_flux_v2.rs with a zero-copy GPU blit shader (cs_blit reading ground_cm, vel_state, wet_state, obstacle_mask -> flux_state_tex + flux_foam_tex), preset UE 5.9 modifiers (source_fill, wave_border, radial_force), and live interactive Space splash / Y flood surge. Rendered all 5 maps into captures_v2 and visually inspected every PNG via read_file.
**Action:**
```
CARGO_INCREMENTAL=0 cargo run --release -p foreplay-player --bin fluid_flux_v2 -- --out-dir port_mounts/port-archives/fluid-flux/captures_v13 && CARGO_INCREMENTAL=0 cargo test --release -p foreplay-render -- fluid_flux_exact_gpu nanite_cluster_gpu fluid_flux_gpu fluid_flip_gpu fluid_particles_gpu && python3 scripts/check_gaps.py
```
**Observation:**
```
All 5 live Metal captures rendered cleanly with zero regression and faster frame times (Waterfall 20.57ms/49 FPS, Coastline 6.97ms/143 FPS with real M_HeightWetUpdate wet darkened shoreline sand, Beach 11.13ms/90 FPS, RiverDynamic 7.21ms/139 FPS with live foaming boulder cascade, Underwater 13.33ms/75 FPS with Snell's Window + shadowed god rays). Full 32/32 GPU test suite PASS in 0.61s; check_gaps.py PASS.
```

## Verifier Notes
32/32 live Apple Silicon Metal GPU tests PASS in 0.61s (including 12/12 UE 5.9 velocity checkpoints L_inf <= 4.77e-7, M_HeightWetUpdate L_inf = 4.88e-4 cm, 120-step cumulative rollout RMSE 0.0168 cm in 0.365 ms/iter); all 5 FluidFlux v13 captures visually verified at 49-143 FPS; check_gaps.py PASS.
