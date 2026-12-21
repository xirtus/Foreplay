# 2026-12-18T19-09-00Z_rays_house_plan_review

- **Timestamp:** `2026-12-18T19:09:00Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-rendering-architecture`
- **Verifier:** `FAIL` via `cargo test -p foreplay-render --lib unified_pipeline --locked` (repaired=False)

## Task
Review raytracing_supremacy_plan.md for Rays House in fp-engine, check RayEngine lessons, and recommend improvements for competing with UE and RAGE on lighting quality and efficiency.

## Context
Foreplay working checkout, primarily foreplay-render, foreplay-player, foreplay-polyamour and foreplay-editor. This was a review. No renderer implementation or original draft edits. Proposed shipping work targets the convergence track.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Separate the first shipping milestone from research proposals and look for the actual player and editor routes.
**Action:**
```
Read /Users/xmacbookm5/.gemini/antigravity/brain/9f059b09-8e62-4317-a6a0-538ea374936a/raytracing_supremacy_plan.md. Searched with rg -n 'render_scene_unified_hdr\(|render_hdr_frame\(' crates/foreplay-player/src crates/foreplay-render/src.
```
**Observation:**
```
Draft Phase 1 bundles VisBuffer, ReSTIR DI, light-tree, opacity, and deformation. The unified player runtime exposes render_hdr_frame. The Fernbank Island binary has a separate renderer and queue submission. Foreplay issue #6 tracks the renderer convergence.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The existing light-resampling pipeline is a prototype. Promote a GPU-resident direct-visibility slice and make the first capture diagnostic.
**Action:**
```
nl -ba crates/foreplay-render/src/wavefront_restir.rs | sed -n '387,486p;614,703p;746,830p;899,1026p;1180,1248p'; inspected gpu_visbuf_3dgs_sr.rs:1703 and polyamour_model.rs:1172.
```
**Observation:**
```
The direct resolve has no selected-light shadow query. Temporal reuse loads the same pixel and light buffer index. The wrapper rebuilds the BVH, creates frame buffers/pipelines, and blocks on RGBA and reservoir readback. The VisBuffer dispatcher also reads back its output. The editor GPU preview uses a box.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Account for dispatch and storage limits before committing to a 4K portability target.
**Action:**
```
Checked wgpu-types-30.0.2/src/limits.rs and wavefront_restir.rs:1082. Evaluated ceil(3840 * 2160 / 64) and 3840 * 2160 * (48 + 64 + 2 * 32) using python3.
```
**Observation:**
```
4K requires 129,600 one-dimensional workgroups versus the default 65,535. The full-frame hit buffer is 506.25 MiB versus the default 128 MiB storage binding limit. Rays, hits and two reservoirs alone are 1.360 GiB. Recommend tiling, bounded queues and separate trace/output resolutions.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use independently verifiable release behavior and compare the same target, hardware and dynamic sequence when making performance claims.
**Action:**
```
Opened https://github.com/juggrnaute/rayengine/releases/tag/v0.1.6-alpha, https://github.com/juggrnaute/rayengine/releases/tag/v0.1.7-alpha, the tagged GPU scene ADR and README, Epic's Lumen and MegaLights documentation, RTXPT Design, the Rockstar developer Q&A, and wgpu v30.0.2 HAL adapter source.
```
**Observation:**
```
RayEngine v0.1.6 attributes timing to several pass changes and its tag supplies a benchmark configuration. v0.1.7 documents foliage jitter and known trade-offs. RTXPT documents visibility-buffer continuation after a ray-traced prepass and layered specular guides. Epic documents shared ray-scene overhead for Lumen and MegaLights. Rockstar discusses calibrated lighting and platform RTGI trade-offs. The installed wgpu HAL exposes experimental ray-query capability conditionally on Metal, DX12 and Vulkan. Capability availability, actual dispatch execution and measured benefit remain separate checks.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Record the available prototype test result and the current integration baseline independently.
**Action:**
```
cargo test -p foreplay-render --lib wavefront_restir --locked
```
**Observation:**
```
Exit 0. Four passed, zero failed, 518 filtered out. This is prototype smoke coverage. The lit-frame test can use a fallback and does not prove a selected-light shadow or on-screen player result.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** An independent unified renderer test failure should be recorded before the first Rays House capture is used as a regression baseline.
**Action:**
```
cargo test -p foreplay-render --lib unified_pipeline --locked
```
**Observation:**
```
Exit 101. Five passed and one failed. The Metal multimesh/gdshader/lightmap/particle test at unified_pipeline.rs:5017 measured [0.0, 0.0, 0.0] where it expected a golden particle billboard.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** Isolate the existing particle test to see whether the assertion also fails outside the suite. Its root cause remains open.
**Action:**
```
cargo test -p foreplay-render --lib --locked unified_pipeline::tests::unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal -- --exact --nocapture
```
**Observation:**
```
Exit 101. Same assertion and RGB result, 0 passed and 1 failed. No source changes were made between runs.
```

## Verifier Notes
The separate Wavefront smoke command passed all four tests. The unified renderer's existing particle test reproduced in isolation. No Rays House player, image-quality, or performance benchmark was run.
