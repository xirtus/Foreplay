# 2026-12-18T20-37-30Z_foreplay_render_resident_particles_rayshouse_seam

- **Timestamp:** `2026-12-18T20:37:30Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-render`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-render --lib unified_pipeline && cargo test --offline --locked -p foreplay-render --lib gpu_visbuf_3dgs_sr` (repaired=True)

## Task
Fix unified_pipeline.rs:5017 particle billboard failure on Apple Silicon Metal without relaxing assertions, add resident Rays House seam to UnifiedSceneRenderer, and eliminate mandatory blocking CPU readbacks in gpu_visbuf_3dgs_sr.rs with VisBuffer->RaysHouseSurface GPU compute bridge.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, owned files: unified_pipeline.rs and gpu_visbuf_3dgs_sr.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run unified_pipeline tests and inspect Stage 3, Stage 8, and AdvancedParticlesGpuRunner to find why the top-center golden particle rendered [0,0,0].
**Action:**
```
cargo test --offline --locked -p foreplay-render --lib unified_pipeline && read_file(unified_pipeline.rs, gpu_particles_advanced.rs)
```
**Observation:**
```
5 passed, 1 failed at unified_pipeline.rs:5017 ([0.0,0.0,0.0]). AdvancedParticleSimInput::new defaults debug_readback=false, so runner.run() leaves simulated particles in GPU storage buffers pt_p/pt_ribbon and returns empty CPU Vecs; build_particle_hdr_vertices_into therefore emitted 0 vertices.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Replace CPU vertex assembly with GPU-driven vertex pulling directly from pt_p and pt_ribbon storage buffers in UNIFIED_PARTICLE_HDR_WGSL, and add opt-in UnifiedRayConfig + UnifiedResidentGpuHandles + UNIFIED_RAYS_SURFACE_PACK_WGSL pre-tonemap seam.
**Action:**
```
edit_file(crates/foreplay-render/src/unified_pipeline.rs)
```
**Observation:**
```
unified_pipeline.rs compiled cleanly and passed 8/8 tests on Metal (including unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal, zero steady-state allocations, and rays_house_seam_resident_handles_and_zero_steady_alloc_metal).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Refactor HardwareVisBufferDispatcher and ForeplaySrUpscaler in gpu_visbuf_3dgs_sr.rs to use GpuBufferPool with render_visbuf_resident/upscale_resident, add WGSL_VISBUF_TO_RAYSHOUSE_SURFACE, and run tests.
**Action:**
```
edit_file(crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs) && cargo test --offline --locked -p foreplay-render --lib gpu_visbuf_3dgs_sr
```
**Observation:**
```
18 passed, 4 failed: (1) readback_resident_frame padded indirect_draws_bytes to .max(32) causing bytemuck::cast_slice OutputSliceWouldHaveSlop on 20-byte structs; (2) ForeplaySR WGSL round() uses ties-to-even while Rust f32::round() uses ties-away-from-zero, causing 0.0328 drift on 0.5x scale.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Keep exact indirect_draws_bytes multiple of 20 in readback_resident_frame and use f32::round_ties_even() in upscale_cpu to match WGSL round(), then re-run both suites.
**Action:**
```
edit_file(crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs) && cargo test --offline --locked -p foreplay-render --lib unified_pipeline && cargo test --offline --locked -p foreplay-render --lib gpu_visbuf_3dgs_sr
```
**Observation:**
```
unified_pipeline: 8 passed, 0 failed; gpu_visbuf_3dgs_sr: 22 passed, 0 failed on Apple Silicon Metal.
```

## Verifier Notes
All 8 unified_pipeline tests and all 22 gpu_visbuf_3dgs_sr tests pass on Metal with 0 unsafe and 0 warnings in owned files.
