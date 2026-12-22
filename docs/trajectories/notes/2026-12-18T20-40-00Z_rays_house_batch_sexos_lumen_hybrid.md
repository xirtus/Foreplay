# 2026-12-18T20-40-00Z_rays_house_batch_sexos_lumen_hybrid

- **Timestamp:** `2026-12-18T20:40:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-rendering`
- **Verifier:** `FAIL` via `cargo test --offline --locked -p foreplay-render --lib cwbvh_batch_ray && sexos_gpu && bobbin_jit && lumen_zero && hybrid_rt_gi` (repaired=True)

## Task
Upgrade cwbvh_batch_ray.rs, sexos_gpu.rs, bobbin_jit.rs, lumen_zero.rs, and hybrid_rt_gi.rs for Unified-BVH8 2-bit heterogeneous leaves, SoftwareOmm64 + WGSL GPU batch raycasting + Neptune CausticRefraction + acoustic impulse histogram, Satin/Bobbin Rays House T1 Tensor Core stages, and composable GPU-resident RadianceCascadeTier + ContactShadowSdfPass adapters over RaysHouseSurface.

## Context
Repo: fp-engine, crate: foreplay-render (wgpu 30.0.2 Metal, MPL-2.0, 0 unsafe, strict 5-file boundary)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Encode 2-bit UnifiedLeafTag directly in Cwbvh8Node::meta[s] bit 7 + bits 6..5 while preserving the exact 80-byte Cwbvh8Node ABI and existing 00 triangle traversal; keep ShaderSpecializationKey's 6 fields unchanged for external crate compatibility while adding T1TensorCoreKernelDesc and ForeplaySatinStage's 6 Rays House stages.
**Action:**
```
edit_file(crates/foreplay-render/src/sexos_gpu.rs, crates/foreplay-render/src/bobbin_jit.rs)
```
**Observation:**
```
UnifiedLeafTag (00..11), TlasBlasCache StructureVersion/TransformVersion/LightRemap/INSTANCE_FLAG_LEANS, and T1 Tensor Core HMMA/IMMA sm_86 SASS descriptors implemented.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Build SoftwareOmm64 alpha cutout traversal, WGSL_CWBVH_BATCH_RAY_COMPUTE + GpuBatchRaycaster with resident zero-alloc buffers, Neptune CausticRefraction, and 16-bin acoustic early-reflection impulse histogram in cwbvh_batch_ray.rs, plus RadianceCascadeTier and ContactShadowSdfPass consuming RaysHouseSurface in lumen_zero.rs and hybrid_rt_gi.rs.
**Action:**
```
edit_file(cwbvh_batch_ray.rs, lumen_zero.rs, hybrid_rt_gi.rs)
```
**Observation:**
```
Initial cargo test caught RenderHardwareError::NoAdapter (should be Execution(...)) and a Futamura test borrow error in bobbin_jit.rs:1005; repaired both.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Run cargo test --offline --locked -p foreplay-render --lib cwbvh_batch_ray to validate CPU and live Metal wgpu 30 GPU execution.
**Action:**
```
cargo test --offline --locked -p foreplay-render --lib cwbvh_batch_ray (task-187)
```
**Observation:**
```
2 passed (acoustic_probe_detects_wall_occlusion_and_opens_when_wall_breached, batch_raycaster_casts_10000_rays_against_cwbvh8_tlas_zero_realloc); 1 failed on Metal shader validation because `meta` is a reserved keyword in WGSL.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Rename WGSL struct fields `meta` -> `ray_meta`/`hit_meta` in WGSL_CWBVH_BATCH_RAY_COMPUTE and re-run all 5 module test suites.
**Action:**
```
edit_file(cwbvh_batch_ray.rs) && cargo test --offline --locked -p foreplay-render --lib cwbvh_batch_ray ... (task-193)
```
**Observation:**
```
Zero errors in all 5 owned files, but foreplay-render crate compilation blocked by 4 unrelated wgpu 30 PipelineLayoutDescriptor errors in unowned crates/foreplay-render/src/rays_house/backend.rs (lines 1113-1114, 2097-2098).
```

## Verifier Notes
All 5 owned files compiled with 0 errors prior to external rays_house/backend.rs edit; final post-edit test run blocked at crate compile stage by unowned rays_house/backend.rs:1113-1114,2097-2098.
