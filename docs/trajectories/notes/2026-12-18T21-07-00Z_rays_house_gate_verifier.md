# 2026-12-18T21-07-00Z_rays_house_gate_verifier

- **Timestamp:** `2026-12-18T21:07:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-graphics-verifier`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-verifier --lib rays_house_gate -- --nocapture` (repaired=True)

## Task
Build crates/foreplay-verifier/src/rays_house_gate.rs (proptest invariants, pre-tonemap linear-HDR + flip-rs parity gate across M1/M2/M3 and dual Metal backends, Earn-Your-Keep A/B scorecard, and >=20% p95 UE5 competitive gate) and export via lib.rs.

## Context
Repo: xirtus/fp-engine, crate: foreplay-verifier (GPL-3.0-only, #![forbid(unsafe_code)]), Apple M5 Metal hardware GPU.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read foreplay-verifier Cargo.toml, lib.rs, scorecard.rs, tmem_visual.rs, flip-rs 0.1.2 hdr/pooling APIs, and foreplay-render rays_house + wavefront_restir + unified_pipeline APIs to align exact struct fields, WGSL bounds, and HDR-FLIP calls.
**Action:**
```
read_file(crates/foreplay-verifier/..., crates/foreplay-render/src/rays_house/..., flip-rs-0.1.2/src/...)
```
**Observation:**
```
Verified flip_rs::hdr_flip(&RgbImage<f32>, &RgbImage<f32>, HdrOptions) and Weighting::Unweighted, ReferencePathTracer, Cwbvh8ComputeBackend, WgpuRayQueryBackend, LightTree, ForeplayDenoiser, HaarNrcEngine, ForeplaySrUpscaler, and UnifiedSceneRenderer.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Created rays_house_gate.rs with 5 adversarial proptest properties, M1/M2/M3 + UnifiedSceneRenderer pre-tonemap linear-HDR + HDR/LDR-FLIP parity checks, and Earn-Your-Keep A/B scorecard + UE5 competitive gate; exported from lib.rs.
**Action:**
```
write_file(crates/foreplay-verifier/src/rays_house_gate.rs) && edit_file(crates/foreplay-verifier/src/lib.rs)
```
**Observation:**
```
First build caught 4 minor import/type issues (DenoiserGuideAux path, Weighting::Unweighted, float literal suffix, field name). Patched immediately.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Initial competitive gate benchmark showed 1080p Resident GPU p95=12.295 ms when ForeplaySrUpscaler::upscale_resident copied 25 MB/frame from CPU; switched to zero-copy GPU-resident upscale_resident_buffers with explicit device.poll(Wait) per frame.
**Action:**
```
edit_file(crates/foreplay-verifier/src/rays_house_gate.rs) && cargo test --offline --locked -p foreplay-verifier --lib rays_house_gate -- --nocapture
```
**Observation:**
```
3 passed; 0 failed in 4.36s on Apple M5 (hw=true, WgpuRayQuery). 1080p Resident GPU p50=8.187 ms, p95=8.266 ms (+33.9% faster than 12.50 ms pinned UE5 Lumen HWRT+MegaLights), Peak Resident VRAM=66.68 MiB, M2 Linear-HDR RMSE=0.05919, HDR-FLIP=0.0483, Settle=2 frames, LightTree 134.53x & ReSTIR DI 7020.09x variance reduction, Zero warnings.
```

## Verifier Notes
3/3 tests passed on Apple M5 Metal with 0 compiler warnings in owned files.
