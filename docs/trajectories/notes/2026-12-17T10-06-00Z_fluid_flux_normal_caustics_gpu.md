# 2026-12-17T10-06-00Z_fluid_flux_normal_caustics_gpu

- **Timestamp:** `2026-12-17T10:06:00Z`
- **Teacher:** `openai/gpt-5.6-luna` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluidflux`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_flux_exact_gpu -- --test-threads=1` (repaired=True)

## Task
Implement verbatim UE 5.9 FluidFlux GPU Normal Map generation (FluxNormalMapGpu / M_GenerateNormalMap.hlsl) and live GPU wave-refracted chromatic Caustics (FluxCausticsGpu / M_CausticsGenerator.hlsl + M_CausticsProcessFrame.hlsl) in crates/foreplay-render/src/fluid_flux_exact_gpu.rs with live Apple Silicon Metal unit tests.

## Context
Repo: fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/fluid_flux_exact_gpu.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit extracted UE 5.9 HLSL kernels (M_GenerateNormalMap.hlsl, M_CausticsGenerator.hlsl, M_CausticsProcessFrame.hlsl) and T3D material functions (MF_NormalSobel3.t3d, MF_EncodeNormal.t3d) to verify exact Sobel neighbor sign convention, Lambert Azimuthal spheremap packing, and Evan Wallace Jacobian focusing formula.
**Action:**
```
read_file(M_GenerateNormalMap.hlsl, M_CausticsGenerator.hlsl, M_CausticsProcessFrame.hlsl, MF_NormalSobel3.t3d, MF_EncodeNormal.t3d)
```
**Observation:**
```
Confirmed MF_NormalSobel3 computes right-minus-left and bottom-minus-top scaled by -0.25 to yield (-dh/dx, -dh/dz) Y-up normals; MF_EncodeNormal packs n.xz / sqrt(8*n.y + 8) + 0.5; M_CausticsGenerator computes sqrt(oldArea / newArea) + bias.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement FluxNormalMapGpu, FluxCausticsGpu, shared Rgba16Float texture/readback helpers, and two live Metal unit tests in fluid_flux_exact_gpu.rs without modifying lib.rs.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_flux_exact_gpu.rs)
```
**Observation:**
```
Added FluxNormalMapGpu, FluxCausticsGpu, FLUID_FLUX_NORMAL_MAP_WGSL, FLUID_FLUX_CAUSTICS_WGSL, refactored readback_rgba16f_texture, and added tests; initial compile had 1 dead_code warning on raw_caustics_tex.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Expose raw_caustics_texture() to resolve warning, test batched GPU execution, and diagnose why 10x10 workgroup shared-memory barrier degraded Metal runtime from 0.281ms to 0.598ms while 28-tap Pass-2 sampling increased bandwidth.
**Action:**
```
Replace 10x10 barrier in Pass 1 with shared cos_i/sin2_base direct evaluation, replace 9-tap Pass 2 with mathematically equivalent 4-tap hardware bilinear Gaussian [1,2,1;2,4,2;1,2,1]/16 with +-0.5px R/B shift along sun_dir.xz, and add 16-step DVFS warmup.
```
**Observation:**
```
CARGO_INCREMENTAL=0 cargo check -p foreplay-render passed with 0 warnings; all 11 fluid_flux_exact_gpu Metal tests passed (flux_normal_map max_err=1.953e-3; flux_caustics_gpu 0.338 ms/step, peak_g=2.500 = 4.07x mean_g, max|R-B|=1.0010, dt_Linf=1.291).
```

## Verifier Notes
0 compiler warnings across check and lib tests; 11/11 Metal compute tests passed in 1.33s.
