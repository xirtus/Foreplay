# 2026-12-18T20-59-00Z_foreplay_rays_house_wave2_pipeline

- **Timestamp:** `2026-12-18T20:59:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-wgpu-raytracing`
- **Verifier:** `PASS` via `cargo check --offline --locked -p foreplay-render --lib && cargo test --offline --locked -p foreplay-render --lib -- unified_pipeline:: rays_house::` (repaired=True)

## Task
Implement persistent RayPipeline (M1-M3 Rays House) and wire it live pre-tonemap into UnifiedSceneRenderer::render_frame with zero steady-state allocations and zero frame-loop readbacks.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, owned files: crates/foreplay-render/src/rays_house/{mod.rs,pipeline.rs}, crates/foreplay-render/src/unified_pipeline.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Replace non-existent GpuBufferPool::has_buffer checks with explicit boolean initialization flags on RayPipeline and fix struct/borrow mismatches (MultiMeshInstanceGpu::transform, Occluder3D variants, local RayQueryInstanceMeta, bind-group pool borrow order).
**Action:**
```
edit_file(crates/foreplay-render/src/rays_house/pipeline.rs) && edit_file(crates/foreplay-render/src/unified_pipeline.rs) && cargo test --offline --locked -p foreplay-render --lib -- unified_pipeline rays_house
```
**Observation:**
```
Compiled cleanly; 23 passed, 2 failed (1 unrelated bobbin_jit substring match; rays_house_seam_resident_handles_and_zero_steady_alloc_metal showed bind_groups_created=2 on frame 2 due to ForeplaySrUpscaler ping-pong parity bind groups).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Diagnosed 3 test behaviors: (1) backend switch from ComputeCwbvh8 to WgpuRayQuery skipped sync_ray_query_as when versions==last_synced_versions -> added need_rq_init fallback; (2) RadianceCascadeTier sky_zenith clamped to >=0.03 and HaarNrcEngine ambient [0.04,0.04,0.05] added blue tint masking 1-bounce red bleed -> lowered floor to respect scene gi.ambient_energy; (3) added shadow-edge reuse guard in M2 spatial shader and ForeplaySR parity warmup in steady-state test.
**Action:**
```
edit_file(crates/foreplay-render/src/rays_house/pipeline.rs) && edit_file(crates/foreplay-render/src/unified_pipeline.rs) && cargo test --offline --locked -p foreplay-render --lib -- unified_pipeline:: rays_house::
```
**Observation:**
```
test result: ok. 25 passed; 0 failed; 0 ignored; 0 measured; 545 filtered out.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Checked downstream foreplay-player compilation, verified zero unsafe in owned files, removed unused test-only UnifiedDrawExtras import from non-test scope, and re-ran final verification.
**Action:**
```
cargo check --offline --locked -p foreplay-render --lib && cargo test --offline --locked -p foreplay-render --lib -- unified_pipeline:: rays_house::
```
**Observation:**
```
cargo check exit 0 (0 warnings in owned files); test result: ok. 25 passed; 0 failed; 0 ignored; 0 measured; 545 filtered out.
```

## Verifier Notes
25/25 unified_pipeline:: and rays_house:: tests pass on Apple Silicon Metal with 0 unsafe and 0 steady-state GPU allocations.
