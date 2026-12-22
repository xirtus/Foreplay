# 2026-12-18T21-09-00Z_foreplay_rays_house_sweep2_rq_vram

- **Timestamp:** `2026-12-18T21:09:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-wgpu-raytracing`
- **Verifier:** `PASS` via `cargo check --offline -p foreplay-render --lib && cargo test --offline -p foreplay-render --lib -- rays_house::pipeline unified_pipeline` (repaired=True)

## Task
Fix stale/missing WgpuRayQuery AS sync on backend switches and eliminate duplicate scene copies and cumulative VRAM over-counting in RayPipeline.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/rays_house/pipeline.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Tracked last_synced_rq_versions separately from last_synced_versions so ComputeCwbvh8->WgpuRayQuery->ComputeCwbvh8 (including scene edits on CWBVH8) always re-syncs rq_blas/rq_tlas. Removed unused duplicate cwbvh_backend/ray_query_backend scene uploads, feature-gated trace buffers, and replaced cumulative buffer_bytes_allocated + double-counted full_pixels*80 with exact live buffer sizes.
**Action:**
```
edit_file(crates/foreplay-render/src/rays_house/pipeline.rs) && cargo test --offline --locked -p foreplay-render --lib -- rays_house::pipeline unified_pipeline
```
**Observation:**
```
4 tests with need_m2=false failed validation on rh_denoise_resolve_encoder copying surf_bytes into 64-byte rh_prev_surf placeholder.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Guarded rh_prev_surf copy with if need_m2 and build_guide pass with if need_den.
**Action:**
```
edit_file(crates/foreplay-render/src/rays_house/pipeline.rs) && cargo check --offline -p foreplay-render --lib && cargo test --offline -p foreplay-render --lib -- rays_house::pipeline unified_pipeline
```
**Observation:**
```
cargo check exit 0 (0 warnings); test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 561 filtered out.
```

## Verifier Notes
14/14 passed including pipeline_backend_switch_cwbvh8_to_ray_query_and_back_same_renderer_metal. Note: --locked rejected by Cargo due to sibling workspace Cargo.toml change requiring Cargo.lock refresh.
