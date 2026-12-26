# Frontier Reasoning & Verified Trajectory — Rays House Dec 23 Wave + Soma 4-Risk & Moonshot Kintsugi Research

- **Date:** 2026-12-23
- **Repo:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine`
- **Branch:** `super-persona-wip-2026-12-21`

## 1. Task & Context
- Complete Wave A SASOS + gap-filling modules (`gaussian_relief`, multi-biome `.fprd` `denoiser`, occlusion-guided `light_tree`, `sasos_world_slab` + `tessera::causal_pages`, `sexos_gpu` + `bobbin_jit` + `SexOsSatinBackend`).
- Wire `pathtracing_turbo` and `soma_hologram_rt` into `crates/foreplay-render/src/rays_house/mod.rs`.
- Run **4 moonshot research agents** on the 4 fragile risks of `Soma-Hologram RT` (`>= 12` moonshots each).
- Run **6 Moonshot Kintsugi research agents** targeting the 6 system-level lags/walls in RT & PT (`>= 12` moonshots each).
- Run zero-gap verification on Apple M5 Metal (`foreplay-render` unit/GPU tests + `fernbank_island --rt-verify`).

## 2. Step-by-Step Reasoning (`reasoning_summary`)
- **Coordinating shared Cargo contention:** Coordinated `0d7c8bf3` (5 files clean, reported 4 `E0609` field names in `backend.rs:3932-3935`), forwarded exact field names to `ea6440ab` (`cwbvh_tris`, `cwbvh_omm_masks`, `tet_rest_transforms`, `gaussian_splats`), waited for `87b3e570` to release `rays_house/mod.rs`, then exported `pathtracing_turbo` and `soma_hologram_rt`.
- **Two quick compile fixes after wiring `pathtracing_turbo.rs`:**
  1. `gpu.device` / `gpu.queue` are private fields returning `Option<&wgpu::Device>` / `Option<&wgpu::Queue>` → switched to `gpu.device().expect(...)` / `gpu.queue().expect(...)` (`lines 1596-1601`).
  2. `wgpu 30` `get_mapped_range()` returns `Result<BufferView, MapRangeError>` → added `.expect(...)` (`lines 1728-1737`).
- **Root-cause diagnosis of 2 remaining test failures:**
  1. `gaussian_relief::joint_slope_adaptive_split_beats_uniform_on_sharp_crease_fixture`: beat uniform on all 3 sharp-crease metrics (`rms 4.064 -> 3.573 mm`, `max 10.940 -> 9.724 mm`, `slope_rms 0.0263 -> 0.0255`). On the smooth base coupon it scored `0.901 mm` vs `0.859 mm` uniform after adding a mild height polish (`0.928 -> 0.901 mm`). Needs either slightly lower pursuit `lambda_s` or adaptive fallback when `curvature` is smooth.
  2. `sasos_world_slab::four_km_flythrough_stays_under_two_ms_streaming_publication_budget`: spiked to `143,602 us` then `64,204 us` in unoptimized debug build under shared CPU load; Kintsugi 2 also confirmed `O(P log P)` eviction sort on every frame in `sasos_world_slab.rs:1311-1323` (`Vec::collect` + `sort_by_key`).
- **Moonshot Kintsugi synthesis:** 6 read-only research agents produced **82 system-level moonshots** (52 gold + 30 stardust), catching concrete bugs (`cwbvh_batch_ray.rs:978` `& 0x03u` bug, `O(N_inst)` linear TLAS scan without AABB check, `wavefront_restir.rs:2092` pre-tonemap `* 0.25`/`.clamp(0,1)`, `pathtracing_turbo.rs` unused `_light_tree` + missing Hero-Wavelength MIS, `denoiser.rs` dropped `rh_react_detail` + `FastFrames` strobe, `backend.rs`/`pipeline.rs` `wait_indefinitely()` readback stalls).

## 3. Exact Actions & Observations
- `cargo test --offline -p foreplay-render --lib -- sexos_gpu bobbin_jit rays_house::backend` (via `ea6440ab`) → **PASS: 26 passed; 0 failed** (`10.70s` run).
- `cargo test --offline -p foreplay-render --lib -- rays_house::soma_hologram_rt rays_house::pathtracing_turbo rays_house::sasos_world_slab rays_house::causal_matsynth rays_house::denoiser rays_house::light_tree tessera::causal_pages --nocapture` (`task-591`) → **37 passed; 2 failed; 1 ignored** (`33.29s`).
  - `soma_hologram_rt`: 6/6 passed.
  - `pathtracing_turbo`: 7/7 passed.
  - `light_tree`: 3/3 passed (`2.73x` wasted occluded ray reduction, `rel_err=0.249%`).
  - `denoiser`: 4/4 passed (`mean_base_rmse=0.18933 -> mean_trained_rmse=0.14274`).
  - `tessera::causal_pages`: 4/4 passed.
  - `gaussian_relief` GPU parity: `max height error 3.725e-9 m, max slope error 3.373e-8`.
- `cargo run --offline -p foreplay-player --bin fernbank_island -- --rt-verify --rt-capture .../scratch/rt_captures_dec23` (`task-598`) → **PASS: `all_passed=true | M1=true M2=true M3=true`** at both `192x128` and `1920x1080` (`WgpuRayQuery` on Apple M5 Metal).
- `cargo test --offline -p foreplay-render --lib -- ...joint_slope_adaptive_split... ...four_km_flythrough...` (`task-620`) → **0 passed; 2 failed** (base coupon `0.901mm` vs `0.859mm`; debug flythrough `64,204 us` vs `2,000 us`).

## 4. Verifier Gate (`verifier`)
- `fernbank_island --rt-verify`: `passed: true` (`M1=true M2=true M3=true` at `192x128` & `1920x1080`)
- `sexos_gpu + bobbin_jit + rays_house::backend`: `passed: true` (`26/26`)
- `soma_hologram_rt + pathtracing_turbo + light_tree + denoiser + tessera::causal_pages`: `passed: true` (`24/24`)
- `gaussian_relief` + `sasos_world_slab` targeted re-run: `passed: false` (2 known failures documented above)
