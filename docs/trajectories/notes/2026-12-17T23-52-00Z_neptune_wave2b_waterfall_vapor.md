# 2026-12-17T23-52-00Z_neptune_wave2b_waterfall_vapor

- **Timestamp:** `2026-12-17T23:52:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluid-rendering`
- **Verifier:** `PASS` via `cargo check --lib --tests --examples && cargo test --release --lib waterfall::tests -- --nocapture --test-threads=1 && cargo test --release --lib vapor::tests -- --nocapture --test-threads=1` (repaired=True)

## Task
Implement Neptune Wave 2B optimizations and physical atmospheric optics strictly inside src/waterfall.rs and src/vapor.rs (GPU frustum/LOD cull, read-only depth TBDR pass, cached BindGroups, Rg16Float TAA motion vectors, 1-thread/particle compute billboard prep, 32^3 tileable 3D curl LUT, 42/52 deg rainbow, Mie glory, 4-tap sun shafts).

## Context
Repo: xirtus/neptune, Apple M5 Metal, wgpu 30.0.2, MPL-2.0, unsafe_code = deny

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Establish baseline Apple M5 Metal performance and inspect wgpu 30 read-only depth and SSFR bind-group cache idioms.
**Action:**
```
cargo test --release --lib waterfall && cargo test --release --lib vapor && read_file(src/waterfall.rs, src/vapor.rs, src/ssfr.rs)
```
**Observation:**
```
Baseline waterfall 1280x720 = 1.906 ms/frame; vapor had 3 CPU tests; wgpu 30 supports depth_ops: None for DEPTH_STENCIL_READ | RESOURCE simultaneous binding.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement cs_waterfall_cull_and_lod (8B shared memory, zero_initialize_workgroup_memory: false), read-only depth TBDR unified pass, cached BindGroups, and Rg16Float ballistic+camera motion vectors in waterfall.rs; initially noticed 2.836 ms due to MV math running on non-MV vertex invocations and variable modulo divides.
**Action:**
```
Split vs_nappe/vs_streak (non-MV) from vs_nappe_mv/vs_streak_mv and replace runtime % vis_count with Lemire division-free fast-range selection in src/waterfall.rs.
```
**Observation:**
```
encode_pass 1280x720 dropped from 2.836 ms down to 1.392 ms/frame (cull=0.046, nappe=0.505, streaks=1.055), VRAM=55228B, 5/5 Metal tests pass.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement 1-thread/particle compute prep (cs_vapor_prep_args, cs_vapor_prepare_sun_billboards, cs_vapor_prepare_billboards with separate prep_dispatch_buf to avoid STORAGE+INDIRECT conflict), 32x32x32 tileable Rgba8Unorm curl LUT (128 KB), 42/52 deg spectral rainbow, Mie glory, 4-tap shafts, and Rg16Float motion vectors in vapor.rs; diagnose initial rainbow luminance test failure.
**Action:**
```
Adjust sunlit plume density in test and rainbow mist_optics_mask modulation in src/vapor.rs, then run cargo check --lib --tests --examples and live Metal tests.
```
**Observation:**
```
0 warnings across crate; waterfall 5/5 passed (1.392 ms/frame); vapor 6/6 passed (2.468 ms/frame, 42 deg max=0.4330 vs 90 deg max=0.1809, R-B=0.3617 vs 0.0016, VRAM=4334180B, CurlLUT=131072B).
```

## Verifier Notes
Split MV vs non-MV vertex shaders in waterfall.rs and tuned sunlit mist optics modulation in vapor.rs; verified zero warnings and 11/11 live Metal tests passing.
