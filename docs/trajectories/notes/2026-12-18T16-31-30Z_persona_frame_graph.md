# 2026-12-18T16-31-30Z_persona_frame_graph

- **Timestamp:** `2026-12-18T16:31:30Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-foreplay-render`
- **Verifier:** `PASS` via `cargo test -p foreplay-render --lib persona_frame_graph` (repaired=False)

## Task
Build unified PersonaFrameGraph in crates/foreplay-render/src/persona_frame_graph.rs (MPL-2.0, #![forbid(unsafe_code)], Debug on public types, zero todo!()) chaining PersonaCrowdAnimGpuPipeline, ChebyshevKanFasciaModel + PERSONA_EYE_WGSL + PERSONA_SKIN_MICRO_WGSL, PersonaHairGpuPipeline (FTL-XPBD + Marschner/vkhr), and WgpuRenderDevice::render_persona_offscreen_rgba, export in lib.rs, verify unit tests and 0 clippy warnings in persona_frame_graph.rs.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render (Rust 2024, wgpu 30, Metal backend on macOS)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect persona_crowd_anim_gpu, persona_skin_eye_gpu, persona_hair_gpu, persona_gpu, gpu_scratch, and foreplay-persona types to reuse exact layouts, shader entry points, and GpuBufferPool without editing existing GPU subsystem modules.
**Action:**
```
read_file(lib.rs, persona_crowd_anim_gpu.rs, persona_skin_eye_gpu.rs, persona_hair_gpu.rs, persona_gpu.rs, gpu_scratch.rs, skin_optics.rs, ecs_components.rs)
```
**Observation:**
```
PersonaCrowdAnimGpuPipeline and PersonaHairGpuPipeline expose pub pipeline and bind_group_layout fields; SkinOpticsVertex is 2 bytes/vertex; ChebyshevKanFasciaModel is 38,672 bytes; GpuBufferPool provides steady-state zero-reallocation buffer and bind-group reuse.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement persona_frame_graph.rs using a single wgpu::CommandEncoder for Steps 1-3 (zero mid-frame CPU readbacks) backed by persistent GpuBufferPool, shared 6-binding BindGroupLayout for cs_kan_fascia_eval/deform, validated render pipelines for PERSONA_EYE_WGSL and PERSONA_SKIN_MICRO_WGSL with uniform/storage sync, LOD-scaled hero hair FTL-XPBD + Marschner/vkhr trace, and Step 4 render_persona_offscreen_rgba composite. Export module and public types in lib.rs.
**Action:**
```
write_file(crates/foreplay-render/src/persona_frame_graph.rs) && edit_file(crates/foreplay-render/src/lib.rs)
```
**Observation:**
```
Module written and exported; noticed LOD switching in set_config also needs hair_assets_uploaded flag so strand_meta, voxels, scalp, segments, CWBVH8 nodes, and vkhr voxels re-upload on LOD change while staying cached in steady state.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add hair_assets_uploaded tracking in PersonaFrameGraphPipeline so set_config LOD changes re-upload static hair buffers once while steady-state frames hit pure GPU buffer reuse.
**Action:**
```
edit_file(crates/foreplay-render/src/persona_frame_graph.rs)
```
**Observation:**
```
5 edits applied cleanly.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Run cargo test for persona_frame_graph and verify zero clippy warnings in persona_frame_graph.rs.
**Action:**
```
cargo test -p foreplay-render --lib persona_frame_graph && cargo clippy -p foreplay-render --lib --tests --no-deps --message-format=short
```
**Observation:**
```
cargo test: test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 502 filtered out; finished in 1.86s. cargo clippy exited 0 with 0 warnings in persona_frame_graph.rs (pre-existing warnings remain in unrelated modules).
```

## Verifier Notes
2/2 Metal GPU tests passed on first build; 0 clippy warnings in persona_frame_graph.rs.
