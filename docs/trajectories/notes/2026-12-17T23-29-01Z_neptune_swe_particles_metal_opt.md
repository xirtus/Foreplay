# 2026-12-17T23-29-01Z_neptune_swe_particles_metal_opt

- **Timestamp:** `2026-12-17T23:29:01Z`
- **Teacher:** `anthropic/claude-opus-4-6` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-compute`
- **Verifier:** `PASS` via `cargo test --manifest-path /Users/xmacbookm5/Projects/deluxeSoftware/neptune/Cargo.toml --release --lib swe && swe_exact && particles -- --nocapture --test-threads=1` (repaired=True)

## Task
Optimize neptune src/swe_exact.rs (lazy stamps -5 MiB, 12x12 separable FluxNormalMapGpu, bind-group caches, 18x18 halo tiling), src/swe.rs (18x18 halo tiling, CoastlineCurlGpu bind-group cache, allocated_vram_bytes), and src/particles.rs (parallel 32-thread cs_prepare_air_field + 64x16 SWE spawn table eliminating 128-strata scan).

## Context
Repo: deluxeSoftware/neptune (wgpu 30.0.2 on Apple Silicon Metal, unsafe_code = deny, MPL-2.0)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run baseline release Metal tests and inspect target structs in swe_exact.rs, swe.rs, and particles.rs. Note that wgpu 30.0.2 removed global_id() and implements Eq+Hash+Clone directly on TextureView, Buffer, and BindGroup.
**Action:**
```
cargo test --release --lib swe / swe_exact / particles && inspect wgpu 30.0.2 api
```
**Observation:**
```
Baseline passes: swe::tests (11), swe_exact::tests (11), particles::tests (15). FluidFluxExactGpu 1024x256=0.484 ms/iter (0.305 ms warmed); FluidFlux 1024x256=0.310 ms/step; FluidParticles 24576 per_frame=0.1517 ms/frame.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement lazy 16-byte dummy stamp buffer in FluidFluxExactGpu::new() with lazy full allocation inside set_exact_stamp() via cloned wgpu::Device, 12x12 separable shared-memory cs_generate_normal_map, Mutex<Vec<...>> bind-group caches on FluxNormalMapGpu/FluxCausticsGpu, and 16x16 18x18 halo tiling in cs_shallow_integrate_height/velocity with zero-division border loading.
**Action:**
```
edit_file(src/swe_exact.rs)
```
**Observation:**
```
11/11 swe_exact::tests pass; FluidFluxExactGpu 1024x256 VRAM drops from 18,875,568 B (18.00 MiB) to 13,632,688 B (13.00 MiB), saving 5,242,880 B (-5.00 MiB / -27.8%).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Initial 16x16 18x18 halo implementation in src/swe.rs stored unpacked 32-byte FluxCell structs (15,552 B shared mem), causing register pressure and failing live_metal_fluid_flux_and_particles_combined_budget.
**Action:**
```
edit_file(src/swe.rs) && cargo test --release --lib swe::tests
```
**Observation:**
```
FAILED: combined_budget took 0.6395 ms/frame (> 0.6000 ms target) and 1024x256 regressed to 5.977 ms/step.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Repack swe.rs 18x18 shared halo tiles as dense vec4<f32>/vec2<f32> arrays (wg_cell_a, wg_cell_b, wg_pipes) with zero-division border indexing, plus CoastlineCurlGpu bind-group caching and allocated_vram_bytes().
**Action:**
```
edit_file(src/swe.rs) && cargo test --release --lib swe::tests
```
**Observation:**
```
REPAIRED: 11/11 swe::tests pass; combined_budget improved to 0.1236 ms/frame and 1024x256 dropped to 0.330-0.377 ms/step.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Parallelize cs_prepare_air_field to @workgroup_size(32, 1, 1) with parallel Hillis-Steele emitter prefix scan and 32-thread min/max reduction, and add cs_build_swe_spawn_table (64x16 grid with coprime permutation filling 256-entry steep/rapids candidate table) for O(1) SWE respawn in try_respawn_from_swe.
**Action:**
```
edit_file(src/particles.rs) && cargo test --release --lib swe / swe_exact / particles -- --nocapture --test-threads=1
```
**Observation:**
```
All tests pass with zero warnings in edited files: swe (25 matched including 11 swe::tests), swe_exact (11/11), particles (16 matched including 15 particles::tests).
```

## Verifier Notes
Verified exact 5.00 MiB (-27.8%) VRAM reduction on 1024x256 FluidFluxExactGpu, zero warnings in edited files (swe.rs, swe_exact.rs, particles.rs), and 100% pass across all 11+11+15 tests.
