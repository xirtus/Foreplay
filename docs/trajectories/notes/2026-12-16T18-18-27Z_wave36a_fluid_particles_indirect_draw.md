# 2026-12-16T18-18-27Z_wave36a_fluid_particles_indirect_draw

- **Timestamp:** `2026-12-16T18:18:27Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluid`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu --nocapture && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo clippy -p foreplay-render --no-deps --tests` (repaired=False)

## Task
Wave 36 (Lane 36A): Add built-in zero-readback GPU indirect billboard render pipeline (FluidParticlesRenderPass + FluidParticlesGpu::init_render_pipeline / encode_draw) to crates/foreplay-render/src/fluid_particles_gpu.rs for Rgba16Float HDR + Depth32Float rendering with live Metal verification.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render (MPL-2.0), backend: wgpu 30 on Apple Silicon Metal; hyper_draw.rs and fernbank_vfx_pass.rs left unmodified for Wave 37 wiring.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect FluidParticlesGpu buffers/layout, FernbankVfxPass, hyper_draw.rs, and fernbank_world_props.rs to match standard-Z Depth32Float (LoadOp::Clear(1.0), CompareFunction::LessEqual), linear Rgba16Float HDR color conventions (target_expects_linear), and vertex read-only storage buffer bindings.
**Action:**
```
read_file(fluid_particles_gpu.rs, fernbank_vfx_pass.rs, hyper_draw.rs, fernbank_world_props.rs) && rg CompareFunction
```
**Observation:**
```
Confirmed hyper_draw.rs uses Rgba16Float scene HDR + Depth32Float cleared to 1.0 with CompareFunction::LessEqual, and FluidParticlesGpu exposes particle_buf (64B stride), alive_indices_buf (u32), and indirect_buf (16B DrawIndirectArgs with vertex_count=6).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Design FluidParticlesRenderPass and FLUID_PARTICLES_RENDER_WGSL with 112-byte GpuFluidRenderUniforms, zero-readback draw_indirect(indirect_args_buffer, 0), velocity-aligned hydrodynamic stretch for PlungeSpray/WadeSplash droplets with Blinn-Phong HDR sun glints, multi-lobe volumetric WaterfallMist (exp(-r2*2.8) + Henyey-Greenstein backlit sun forward-scattering + cool sky shadow wrap), and frothy SurfFoam, using PREMULTIPLIED_ALPHA_BLENDING and Depth32Float LessEqual depth_write=false.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs)
```
**Observation:**
```
Added GpuFluidRenderUniforms, FLUID_PARTICLES_RENDER_WGSL (vs_fluid_particle/fs_fluid_particle), FluidParticlesRenderPass, FluidParticlesGpu::{init_render_pipeline, with_render_pipeline, has_render_pipeline, render_pass, encode_draw}, and live Metal test live_metal_fluid_particles_indirect_billboard_draw_renders_to_hdr.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify WGSL compilation, 8,192-particle compute + zero-readback indirect HDR rendering, Depth32Float occlusion rejection, combined FluidFlux+FluidParticles budget, and zero clippy warnings in fluid_particles_gpu.rs.
**Action:**
```
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu --nocapture && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo clippy -p foreplay-render --no-deps --tests && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- live_metal_fluid_flux_and_particles_combined_budget --nocapture
```
**Observation:**
```
5/5 fluid_particles_gpu tests passed (lit_pixels=800/16384, max_hdr_channel=1.146, total_energy=1565.43, occluded_lit=0, 0 validation errors), 0 clippy warnings in fluid_particles_gpu.rs, combined FluidFlux+FluidParticles Metal frame time = 0.2973 ms/frame.
```

## Verifier Notes
All 5 fluid_particles_gpu Metal tests passed on first run with 0 wgpu validation errors and 0 clippy warnings in fluid_particles_gpu.rs.
