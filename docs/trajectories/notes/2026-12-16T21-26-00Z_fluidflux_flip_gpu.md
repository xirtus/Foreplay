# 2026-12-16T21-26-00Z_fluidflux_flip_gpu

- **Timestamp:** `2026-12-16T21:26:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-fluid-sim`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test -p foreplay-render -- fluid_flux_gpu && CARGO_INCREMENTAL=0 cargo test -p foreplay-render -- fluid_flip_gpu` (repaired=True)

## Task
Upgrade FluidFluxGpu (512x512/1024x256, rock-mesh bed baking, Froude hydraulic jumps, GPU JFA Coastline SDF + 21-frame breaking wave curl LUT) and create FluidFlipGpu narrow-band 3D APIC/FLIP + Ihmsen whitewater solver on Apple Silicon Metal.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render (MPL-2.0, wgpu 30)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect fluid_flux_gpu.rs, verbatim FluidFlux HLSL exports, and WaveProfile PNG channels to extract exact JFA initialization, Niagara coastline wave profile, and ground collision equations.
**Action:**
```
read_file(fluid_flux_gpu.rs) && python3 inspect(fluidflux_verbatim_hlsl.json, T_DefaultWaveProfile_Forard.png)
```
**Observation:**
```
Verified 64x128 WaveProfile LUT encodes horizontal curl dx (centered at ~88/255), vertical height dy, and foam across shoaling -> hollow barrel curl -> plunge -> wash bore; baseline 8 fluid_flux_gpu tests pass in 0.75s.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add bake_mesh_heights_into_swe_bed, Froude hydraulic jump aeration scaled by foam_wave_gen (preserving isolated foam advection tests), and CoastlineCurlGpu (JFA+1 with dynamic uniform step slots + 21x64 curl LUT) into fluid_flux_gpu.rs.
**Action:**
```
edit_file(fluid_flux_gpu.rs) && cargo test -p foreplay-render -- fluid_flux_gpu
```
**Observation:**
```
3 new tests failed initially: (1) pow(sin(PI), 1.15) produced NaN in f32 when sin(PI)=-8.74e-8 and pow(0.0, 1.65) in WGSL Metal; (2) 512x512 wave needed 24 substeps to reach outer ring; (3) test chute surface (0.86m) sat below basin tailwater (1.10m).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Clamp sin().max(0.0) in Rust LUT synthesis and max(web, 1e-5) before pow() in WGSL, extend 512x512 test substeps, and raise chute elevation above basin level.
**Action:**
```
edit_file(fluid_flux_gpu.rs) && cargo test -p foreplay-render -- fluid_flux_gpu
```
**Observation:**
```
All 11 fluid_flux_gpu tests passed (512x512 0.574 ms/step, 1024x256 0.473 ms/step, JFA max_sdf_err=0.000m).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Implement FluidFlipGpu in fluid_flip_gpu.rs using fixed-point atomic<i32> quadratic B-spline APIC P2G, staggered MAC projection with Jacobi pressure, 95% FLIP/5% PIC G2P, and Ihmsen whitewater classification.
**Action:**
```
write_file(fluid_flip_gpu.rs) && edit_file(lib.rs) && cargo test -p foreplay-render -- fluid_flip_gpu
```
**Observation:**
```
WGSL validation caught reserved WGSL keyword meta in FlipParticle; second run caught rock-bed splash threshold where MAC solid boundary cushioned particles inside voxel_y <= bed_y + 1.05*dx.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Rename WGSL field meta -> kind_flags, remove +dx solid inflation, include boundary-voxel pressure deflection in splash detection, switch 3D workgroups to coalesced 8x4x2 with DMA clear_buffer, and serialize live_metal GPU test timing contention.
**Action:**
```
edit_file(fluid_flip_gpu.rs, fluid_flux_gpu.rs) && 3x cargo test -p foreplay-render -- fluid_flux_gpu && cargo test -p foreplay-render -- fluid_flip_gpu && cargo check -p foreplay-render -p foreplay-player --bins
```
**Observation:**
```
11/11 fluid_flux_gpu tests passed across 3 consecutive runs; 3/3 fluid_flip_gpu tests passed (4.501 ms/step for 64x48x64, 8192 particles); foreplay-player binaries compiled cleanly.
```

## Verifier Notes
All 11 fluid_flux_gpu tests and 3 fluid_flip_gpu tests passed on Apple Silicon Metal with 0 warnings in foreplay-render.
