# 2026-12-18T22-06-00Z_causal_matsynth_rays_house

- **Timestamp:** `2026-12-18T22:06:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-gpu-graphics`
- **Verifier:** `PASS` via `cargo test --offline -p foreplay-render --lib -- rays_house` (repaired=True)

## Task
Implement Causal-Driven Matsynth, HoloPrism micro-relief with Halley self-shadowing, ClusterProjectionDelta F/F^-1 deformation-tensor micro-BRDF, ChebyshevBrdf64 glints/structural color, combustion LightTree injection, and optical->causal radiative drying in foreplay-render::rays_house.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, owned files: causal_matsynth.rs, mod.rs, pipeline.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read CausalField structs (WorldFieldCell32, ResponseCardGpu128, ClusterProjectionDelta), FabricOptics, ChebyshevBrdf64, HoloPrismFace64, and RayPipeline to align WGSL layouts and pipeline hooks.
**Action:**
```
read_file(causal_field.rs, fabric_optics.rs, neural_wavelet_gi.rs, gen2_moonshots.rs, rays_house/pipeline.rs)
```
**Observation:**
```
Verified exact byte layouts (WorldFieldCell32=32B, ClusterProjectionDelta=32B, ResponseCardGpu128=128B, HoloPrismFace64=64B, ChebyshevBrdf64=64B) and RayPipeline::execute_pre_tonemap compute stage sequence.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Create causal_matsynth.rs with MatsynthCausalTile (#[repr(C)], 8416 B), compile_matsynth_height_to_holoprism, extract_matsynth_chebyshev_brdf, extract_combustion_lights, and 4 WGSL compute shaders (eval, shade, radiative accum, radiative feedback), then wire into RayPipeline.
**Action:**
```
write_file(causal_matsynth.rs) && edit_file(mod.rs, pipeline.rs)
```
**Observation:**
```
Initial Metal run failed Naga validation: storage pointer parameter in sample_matsynth_texel and typo MATSYNTH_TILE_DIM.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Move sample_matsynth_texel directly into WGSL_CAUSAL_MATSYNTH_EVAL without storage pointer params, add COPY_SRC on cm_surface_aux, fix ClusterProjectionDelta rut_disp_y word offset (words1.w instead of words1.y), and verify grazing HoloPrism crest-vs-valley geometry.
**Action:**
```
edit_file(causal_matsynth.rs, pipeline.rs) && cargo test --offline -p foreplay-render --lib -- rays_house
```
**Observation:**
```
test result: ok. 33 passed; 0 failed; 0 ignored; 0 measured; 557 filtered out; finished in 3.34s.
```

## Verifier Notes
All 33 rays_house tests (including 7 new Causal Matsynth CPU + Apple Silicon Metal GPU tests) passed with zero steady-state allocations.
