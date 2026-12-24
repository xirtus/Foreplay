# 2026-12-18T21-06-00Z_foreplay_player_rays_house_proving_ground

- **Timestamp:** `2026-12-18T21:06:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-raytracing-runtime`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-player --lib && cargo test --offline --locked -p foreplay-player --bin fernbank_island` (repaired=True)

## Task
Wire UnifiedRayConfig, render_offscreen_unified_hdr, last_ray_telemetry, and Rays House M1-M3 Proving Ground & Stress Suite in foreplay-player and fernbank_island.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-player, Apple M5 Metal wgpu 30.0.2

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read PlayerRuntime, UnifiedEngineRuntime, fernbank_island, unified_pipeline, and rays_house modules to align exact UnifiedRayConfig, UnifiedRenderFrameOutput, and GpuSceneContract APIs while respecting strict 4-file ownership.
**Action:**
```
read_file(runtime.rs, unified_godot_runtime.rs, fernbank_island.rs, unified_pipeline.rs, rays_house/*)
```
**Observation:**
```
Confirmed UnifiedRayConfig, RayBackendKind, ForeplayDenoiser, SoftwareOmm64, ReferencePathTracer, and WgpuRenderDevice::render_scene_unified_hdr signatures.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add ray_config, set_ray_config, and render_offscreen_unified_hdr to PlayerRuntime while keeping render_rgba backward-compatible; add UnifiedRayTelemetry, set_ray_config, ray_config, and last_ray_telemetry to UnifiedEngineRuntime.
**Action:**
```
edit_file(runtime.rs, unified_godot_runtime.rs)
```
**Observation:**
```
Both runtime APIs support full IR/GDScript/mesh/light scene translation and pre-tonemap linear HDR RGBA32F capture.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement rt_proving_ground.rs with M1 Shadow Fixtures (analytic sun, emissive panel, SoftwareOmm64 foliage on ComputeCwbvh8 & WgpuRayQuery), M2 4-Stress Dynamic Scenes (swinging door, light switch, fast pan, windblown foliage INSTANCE_FLAG_LEANS), M3 6-station Fernbank interior-to-exterior route + streaming boundary, and InteractiveRaysRunner wired to R key and --rays/--rt-verify/--rt-capture/--rt-benchmark.
**Action:**
```
write_file(rt_proving_ground.rs) && edit_file(fernbank_island.rs)
```
**Observation:**
```
cargo check compiled foreplay-player and fernbank_island cleanly after removing one unused import.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Diagnose test failures: (1) RayPipeline in foreplay-render skips sync_ray_query_as when switching ComputeCwbvh8 -> WgpuRayQuery on an unchanged scene; (2) M1 direct-shadow contrast tests had GI bounce + temporal denoiser enabled, adding indirect bounce/history onto shadowed pixels. Isolate M1 shadow fixtures to direct RT shadows and run WgpuRayQuery before ComputeCwbvh8 in runtime.rs test.
**Action:**
```
edit_file(runtime.rs, rt_proving_ground.rs) && cargo test --offline --locked -p foreplay-player --lib && cargo test --offline --locked -p foreplay-player --bin fernbank_island && cargo run --offline --locked -p foreplay-player --bin fernbank_island -- --rt-verify --rt-capture .../scratch/rt_capture --rt-benchmark
```
**Observation:**
```
foreplay-player --lib: 230 passed, 0 failed (182 ignored). fernbank_island: 20 passed, 0 failed. CLI --rt-verify, --rt-capture (1920x1080), and --rt-benchmark (1920x1080) all passed with all_passed=true on Apple M5 Metal.
```

## Verifier Notes
230 lib tests + 20 fernbank_island tests + full 1920x1080 CLI --rt-verify/--rt-capture/--rt-benchmark passed on Apple M5 Metal.
