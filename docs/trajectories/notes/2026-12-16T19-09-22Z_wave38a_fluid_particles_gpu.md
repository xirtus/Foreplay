# 2026-12-16T19-09-22Z_wave38a_fluid_particles_gpu

- **Timestamp:** `2026-12-16T19:09:22Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-fluid-particles`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu fluid_flux_gpu --nocapture --test-threads=1 && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo clippy -p foreplay-render --no-deps --tests && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -p foreplay-player --bin fluid_flux --tests` (repaired=False)

## Task
Wave 38A: Upgrade crates/foreplay-render/src/fluid_particles_gpu.rs to 24,576 Niagara-class waterfall particles, rock-ledge capsule collision + plunge-pool eruption, continuous waterfall_sheet_stream emitter, and photoreal daylight mist/droplet WGSL shading while preserving backward-compatible public signatures and < 0.5 ms/frame Metal compute.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render (Metal wgpu 30 on Apple Silicon). Downstream foreplay-player/bin/fluid_flux.rs is owned by Lane 38B and untouchable.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit external callers in foreplay-render and foreplay-player before altering any public structs or GPU uniform layouts, and diagnose why the waterfall looked sparse and holographic.
**Action:**
```
read_file on fluid_particles_gpu.rs, fluid_flux_gpu.rs, hyper_draw.rs, and crates/foreplay-player/src/bin/fluid_flux.rs
```
**Observation:**
```
fluid_flux.rs instantiates FluidParticlesConfig and FluidParticlesNiagaraParams without ..Default::default(), so adding public fields would break Lane 38B compilation. GpuFluidParticlesUniforms has no external constructors. Root hologram/missing-water causes: 8,192 uniform emitter split, 4-7 cm sub-pixel droplets, short lifetimes, zero mid-fall rock-ledge deflection, weak plunge-pool bounce, and cyan-tinted additive rim_transmit mist.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Scale default particles to 24,576 with workgroup shared-memory compaction to avoid 3x global atomic contention, add WaterfallStream/WaterfallSheetStream spillway pouring, embed 3 capsule rock-ledge colliders into expanded 176-byte GpuFluidParticlesUniforms, add mid-fall shatter + water_level_y plunge eruption in cs_step_fluid_particles, and replace holographic mist/droplet shading in fs_fluid_particle.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs)
```
**Observation:**
```
Added WaterfallStream, WaterfallSheetStream, FluidRockLedgeCollider, derive_rock_ledges_from_emitters, workgroup compaction (wg_alive_count / wg_local_indices[64]), 3-ledge deflection + shatter, plunge-pool eruption, photoreal mist (exp(-r2 * 2.4), basalt wrap, no neon), velocity-stretched water streaks (stretch 1.0..5.5, foam core vec3(0.94, 0.97, 1.0)), and cellular SurfFoam.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Benchmark and verify live Apple Silicon Metal compute, rock-ledge deflection, plunge-pool mist eruption, and HDR billboard rendering with serialized GPU scheduling and check parallel test behavior.
**Action:**
```
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu fluid_flux_gpu --nocapture --test-threads=1
```
**Observation:**
```
Exit 0: 14 passed; 0 failed (1.48s). 24,576 Metal compute: batched=0.2862 ms/step, per_frame=0.1602 ms/frame; impacted_ledge=4705, impacted_water=5415; combined FluidFlux + FluidParticles = 0.4368 ms/frame (< 0.6 ms target); Rock-ledge + plunge eruption test impacted_ledge=2280, impacted_water=1180, mist_count 637 -> 2018; indirect HDR draw lit_pixels=1464/16384. (Parallel cargo test without --test-threads=1 passes all 6 fluid_particles_gpu tests at 0.3214 ms/frame but triggers Metal queue contention on fluid_flux_gpu::tests::live_metal_fluid_flux_and_particles_combined_budget at 1.0474 ms/frame vs 0.8278 ms/frame baseline.)
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify zero clippy warnings in fluid_particles_gpu.rs and confirm downstream foreplay-player fluid_flux compiles without signature breakage.
**Action:**
```
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo clippy -p foreplay-render --no-deps --tests && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -p foreplay-player --bin fluid_flux --tests
```
**Observation:**
```
Exit 0 on both commands. Zero warnings emitted for fluid_particles_gpu.rs; foreplay-player binary and tests checked cleanly with zero fluid-module warnings.
```

## Verifier Notes
All 14 single-threaded Metal tests pass (0.1602 ms/frame per-frame / 0.2862 ms/step batched for 24,576 particles; 0.4368 ms/frame combined with FluidFluxGpu). Zero warnings in fluid_particles_gpu.rs and clean downstream foreplay-player check.
