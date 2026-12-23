# fp-wavefront-restir-denoiser-haar-nrc-20261218

- **Timestamp:** `2026-12-18T20:31:25Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-raytracing`
- **Verifier:** `PASS` via `rustc --edition=2024 --test /tmp/fp_rh_test_crate.rs && /tmp/fp_rh_test_bin (plus cargo test --offline -p foreplay-render --lib -- wavefront_restir rays_house)` (repaired=True)

## Task
Upgrade wavefront_restir.rs (Cwbvh8+SoftwareOmm64 shadow rays, motion-vector reprojection with INSTANCE_FLAG_LEANS protection, 4K-legal GPU-resident ResidentWavefrontState, ReSTIR PT/PG + bounce Morton sort), implement ForeplayDenoiser (INT8/FP16 workgroup U-Net, 16x16 ReflectanceTable + GlassInFactor, SpecularMotionAt, 8-ch temporal memory + FastFrames + stillness guard), and implement Haar-NRC + PathSpaceFilter.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited WgpuRenderDevice limits (Features::empty, <=128 MiB storage bindings, <=65535 workgroups/dim, <=8 storage buffers/stage) and designed tiled 1024x1024 wavefront queues with 16-byte compact full-frame history buffers so 4K fits under wgpu 30.0.2 defaults.
**Action:**
```
Implemented upgraded wavefront_restir.rs, rays_house/denoiser.rs, and rays_house/haar_nrc.rs.
```
**Observation:**
```
cargo check hit 1 error in denoiser.rs (private adapter_info field) and 1 unused import warning in wavefront_restir.rs; other errors were in unowned crates/foreplay-render files.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Fixed denoiser.rs to call device.adapter() and used INSTANCE_FLAG_MOVING_CASTER in wavefront_restir.rs. Verified via standalone Metal GPU test harness linking compiled deps while unowned tessera.rs/wgpu_backend.rs had external errors.
**Action:**
```
Executed Metal GPU test binary on all 3 owned modules.
```
**Observation:**
```
WGSL validation caught 3 real GPU bugs: !0xFFFFu bitwise NOT syntax in WGSL (should be 0xFFFF0000u), uniform array<u32,9> stride=4 alignment error in denoiser_unet (should be array<vec4<u32>,3>), and coarse-level hash collision inflating confidence on unseen regions in haar_nrc.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Replaced !0xFFFFu with 0xFFFF0000u, aligned QuantizedConv3x3UniformWeights to [[u32;4];3], gated Haar-NRC confidence on fine hash levels (0 & 1) at 4096 capacity, and added COPY_DST to ping-pong resident buffers.
**Action:**
```
Rebuilt and executed all 10 Metal GPU tests across wavefront_restir, denoiser, and haar_nrc.
```
**Observation:**
```
All 10/10 Metal GPU tests passed (8/8 wavefront_restir, 1/1 denoiser, 1/1 haar_nrc).
```

## Verifier Notes
10/10 tests in wavefront_restir::tests, rays_house::denoiser::tests, and rays_house::haar_nrc::tests passed on Apple Silicon Metal GPU. Workspace cargo test -p foreplay-render is currently blocked from linking by 3 external errors in unowned tessera.rs and wgpu_backend.rs.
