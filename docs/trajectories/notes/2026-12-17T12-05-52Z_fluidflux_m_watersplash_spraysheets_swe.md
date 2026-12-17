# 2026-12-17T12-05-52Z_fluidflux_m_watersplash_spraysheets_swe

- **Timestamp:** `2026-12-17T12:05:52Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgsl-gpu-vfx`
- **Verifier:** `PASS` via `cargo test -p foreplay-render fluid_particles` (repaired=True)

## Task
Upgrade crates/foreplay-render/src/fluid_particles_gpu.rs to implement UE 5.9 FluidFlux M_WaterSplash.vs.hlsl camera-pull WPO, M_WaterSplash.ps.hlsl volumetric dual-normal cloud shader (Soft=2.0, ColorScale=0.6, Alpha=2.8, FadeDistance=1.0m), Suprasurfer SpraySheets tearing noise, and dense stratified active-zone SWE spawning while preserving public Rust APIs and 0.5 ms/frame Metal compute budget.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/fluid_particles_gpu.rs, backend: Apple Metal via wgpu.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Initial test run had 2 failures: WPO cliff depth test assumed near/far=[0.15,2500] instead of PerspectiveCamera3D [0.1,1000] putting rock at 6.48m, and 24576 step compute shader incurred extra SWE loop register pressure plus 12-way GPU test queue contention.
**Action:**
```
Inspect PerspectiveCamera3D projection defaults and cs_step_fluid_particles SWE specialization points in fluid_particles_gpu.rs.
```
**Observation:**
```
PerspectiveCamera3D uses near=0.1, far=1000.0; cs_step_fluid_particles unconditionally inlined 128-stratum try_respawn_from_swe loop even when swe_enabled == false.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Factor compute step into step_fluid_particle_cell(idx, allow_swe) with cs_step_fluid_particles_fast (allow_swe=false) selected in encode_step when swe_field_desc.is_none(), and compute exact cliff depth via cam.view_projection_matrix() * Vec4(0,2,0.25,1) alongside occlusion verification at z=2.0.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) + cargo test -p foreplay-render fluid_particles -- --nocapture
```
**Observation:**
```
11/12 passed; WPO test passed (wpo_lit=58 px, occluded=0); 24576 standalone passed (batched=0.3501 ms/step, per_frame=0.2166 ms/frame) while 12-way parallel Metal queue hit 0.5404 ms/step.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Serialize GPU-executing unit tests in mod tests via METAL_GPU_TEST_GUARD and validate both cs_step_fluid_particles and cs_step_fluid_particles_fast entry points on Metal without relaxing the <0.5 ms/frame performance assertion.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) + cargo test -p foreplay-render fluid_particles && cargo check -p foreplay-player --bin fluid_flux_v2 && cargo test -p foreplay-render fluid_flux
```
**Observation:**
```
0 warnings; 12/12 fluid_particles tests passed (batched=0.3245 ms/step, per_frame=0.2042 ms/frame); 22/22 fluid_flux tests passed (combined budget 0.4043 ms/frame < 0.6000 ms); fluid_flux_v2 checked cleanly.
```

## Verifier Notes
0 warnings, 12/12 fluid_particles tests passed; 22/22 fluid_flux integration tests passed; foreplay-render and fluid_flux_v2 checked cleanly.
