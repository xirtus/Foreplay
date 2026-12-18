# 2026-12-18T20-41-00Z_rays_house_scene_backend_lighttree_refpt

- **Timestamp:** `2026-12-18T20:41:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-raytracing`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-render --lib rays_house -- --nocapture` (repaired=True)

## Task
Implement decoupled GpuSceneContract, dual Cwbvh8ComputeBackend + WgpuRayQueryBackend, GPU LightTree with 0.125 defensive mixture, and headless pre-tonemap linear-HDR ReferencePathTracer in foreplay-render::rays_house.

## Context
Repo: fp-engine, crate: foreplay-render, wgpu 30.0.2 on Apple Silicon Metal

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect rays_house/mod.rs, sexos_gpu.rs, arbor_nanite_gpu.rs, gen2_moonshots.rs, wgpu_backend.rs, and wgpu 30.0.2 / naga 30.0.2 ray_query APIs in cargo registry to verify exact BLAS/TLAS/WGSL syntax and ExperimentalFeatures requirements.
**Action:**
```
read_file & rg on wgpu-30.0.2/wgpu-hal-30.0.2/naga-30.0.2
```
**Observation:**
```
Metal supports wgpu::Features::EXPERIMENTAL_RAY_QUERY with create_blas/create_tlas, enable wgpu_ray_query;, RayDesc, rayQueryProceed candidate intersections, and naga reserves 'meta' as a keyword.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement scene_contract.rs, light_tree.rs, backend.rs, and reference_pt.rs reusing Cwbvh8, TlasBlasCache, SoftwareOmm64, CanopyGaussianSplat48, HoloPrismFace64, UnifiedHoloBrick64, and TetCageRestBind/Deformed.
**Action:**
```
write_file on the 4 owned rays_house modules && cargo test --offline --locked -p foreplay-render --lib rays_house
```
**Observation:**
```
First run hit wgpu 30 get_mapped_range() Result return, u64 storage limit, and agx_tonemap_srgb [f32;3] signature. Fixed all 4.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Diagnose WGSL 'meta' reserved keyword error, ReferencePT VNDF PDF mismatch (D*ndoth/(4*vdoth) instead of D*G1(v)/(4*ndotv)), authored normal winding for Beer-Lambert slab, and missing contract_id across separate GpuSceneContracts.
**Action:**
```
edit_file on light_tree.rs, backend.rs, scene_contract.rs, reference_pt.rs && cargo test --offline --locked -p foreplay-render --lib rays_house
```
**Observation:**
```
16/17 passed; cwbvh8_tet_cage_f_inv_hits_deformed_mesh_without_blas_rebuild hit auto-derived BindGroupLayout mismatch (12 vs 11) because trace_batch didn't reference lights.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use explicit BindGroupLayout + PipelineLayoutDescriptor (bind_group_layouts: &[Some(...)], immediate_size: 0) for both Cwbvh8ComputeBackend and WgpuRayQueryBackend trace_pipelines.
**Action:**
```
edit_file(backend.rs) && cargo test --offline --locked -p foreplay-render --lib rays_house -- --nocapture
```
**Observation:**
```
test result: ok. 17 passed; 0 failed; 0 ignored; WgpuRayQuery (rq_supported=true) and Cwbvh8Compute both passed all 3 Milestone-1 shadow fixtures on Metal.
```

## Verifier Notes
17 passed, 0 failed on Apple Silicon Metal; 0 warnings in rays_house modules.
