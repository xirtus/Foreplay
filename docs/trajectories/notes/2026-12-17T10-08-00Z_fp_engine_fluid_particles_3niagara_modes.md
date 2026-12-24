# 2026-12-17T10-08-00Z_fp_engine_fluid_particles_3niagara_modes

- **Timestamp:** `2026-12-17T10:08:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluid`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1` (repaired=True)

## Task
Upgrade crates/foreplay-render/src/fluid_particles_gpu.rs to implement all three authentic UE 5.9 FluidFlux Niagara waterfall/splash particle visual modes (M_WaterSplash, M_SplashDrop, M_SplashFlipbook) and 70/30 SWE chute spawning while preserving all public APIs and passing live Metal tests.

## Context
Repo: fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/fluid_particles_gpu.rs, Apple Silicon Metal wgpu 30

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Extract exact UE 5.9 material HLSL, Niagara emitter RapidIterationParameters, float curves, and PNG profiles from port_mounts/oracle-runs/ue59-fluidflux/exports before editing.
**Action:**
```
read_file(M_SplashDrop.hlsl, M_SplashFlipbook.hlsl, M_WaterSplash.t3d, MF_Splash.t3d, NS_SimpleSplash.t3d, NS_FluxSplashArea.t3d, T_SplashDrop.png, T_Splash_N.png, T_WaveFoam.png)
```
**Observation:**
```
Verified M_SplashDrop Opacity=alpha^2*2.0 and ScaleSpriteSizeBySpeed Max=(0.3,12.0), M_SplashFlipbook 4x2 SubImageSize with DepthFade and sunlit forward scatter, M_WaterSplash FadeDistance=100cm, FluidDrag=3.0, and Scale_Alpha curve (0 -> 1.0@0.16 -> 0.95@0.50 -> 0).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add FluidParticleKind::CrestSpray=5, align FluidParticlesConfig defaults (mist_drag=3.0, droplet_drag=1.5), upgrade try_respawn_from_swe for 70% PlungeSpray / 30% WaterfallMist on steep chutes, and implement the 3 visual branches in FLUID_PARTICLES_RENDER_WGSL.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1
```
**Observation:**
```
7/8 passed; mist HDR opacity exceeded 0.45 mean_a (0.475) because mist_alpha_curve stays near 0.95..1.0 across [0.16, 0.50].
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Lower KIND_MIST per-sprite base opacity to 0.044..0.070 (cap 0.075) so overlapping backlit mist stays translucent, add branchless mist_alpha_curve, and add live Metal tests for all 3 Niagara visual modes and 70/30 SWE waterfall spawning.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1 --nocapture
```
**Observation:**
```
9/10 passed; isolated 16 m/s PlungeSpray droplet showed 6.50x aspect ratio (2x13 px) but low premultiplied backlit lum=0.069 because forward-transmission lobe missed sun_local.z=-0.52.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Add broad water-droplet forward-transmission and leading head/Fresnel sparkle highlight while calibrating single-streak vs multi-sheet HDR radiance, then re-verify Metal tests, clippy, and foreplay-player integration.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player -- fernbank_fluid_particles_hdr_indirect_draw_validates_on_metal && CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1 --nocapture
```
**Observation:**
```
10/10 fluid_particles_gpu Metal tests passed (0.3265 ms/step batched, 0.2106 ms/frame, 6.50x Drop stretch, 24->120px Flipbook expansion + DepthFade, 69.4%/30.6% SWE spawn), 1/1 foreplay-player Metal test passed, 0 warnings in fluid_particles_gpu.rs.
```

## Verifier Notes
10/10 Metal unit tests passed with 0 validation errors and 0 clippy warnings in fluid_particles_gpu.rs; foreplay-player fernbank_fluid_particles_hdr_indirect_draw_validates_on_metal also passed.
