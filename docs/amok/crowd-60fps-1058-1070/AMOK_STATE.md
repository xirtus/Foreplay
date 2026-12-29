# AMOK State — Wave 6 (`crowd-60fps-1058-1070`)

- **Branch:** `gemini/crowd-60fps-1058-1070`
- **Handovers:** `#1070` (Real `NEDO0001` GPU Cloth) + `#1058` (GPU Muscles & Resident Flesh Crowd)
- **Status:** `COMPLETE — VERDICT: SHIP (0 P0 / 0 P1)`
- **Final Verification (`--release --locked`, Apple M5 Metal UMA):**
  - Non-GPU build (`cargo check --release --locked -p foreplay-people --lib --tests --examples`): **PASS (0 warnings in `foreplay-people`)**
  - GPU Lib Unit Tests (`cloth_lod_gpu`, `muscles_gpu`, `flesh_gpu`, `nedo_gpu`, `dual_pack`, `jiggle_modal_gpu`): **`10/10 PASS`**
  - GPU Integration Tests (`cloth_lod_gpu` 2/2, `nedo_v2_gpu` 3/3, `crowd_100p_pipeline_gpu` 2/2, `muscles_gpu` 2/2, `flesh_resident_gpu` 2/2): **`11/11 PASS`**
  - Full-Stack 100p Benchmark (`crowd_100p_60fps_bench --json`):
    - `f16_lod_20h_80w`: **`ts_p50 = 14.123 ms` (`70.8 FPS` GPU)**, **`wall_p50 = 15.532 ms` (`64.4 FPS` Wall)**, `all_finite = true`, **`meets_60fps_16_67ms = true`**
    - `f32_lod_20h_80w`: `ts_p50 = 17.078 ms`, `wall_p50 = 18.704 ms`, `meets_60fps_16_67ms = false`
    - `f16_100p_hero_4r`: `cloth_only_ts = 60.056 ms` (`1.36x` vs Wave 5's `81.975 ms`)
  - `nedo_v2_gpu_bench --json`: `f16_1p_fwd_ts_p50 = 0.410 ms` (`4.32x` vs `1.773 ms` FP32), `f16_100p_step_ts_p50 = 59.804 ms` (`1.30x` vs `77.520 ms`), `f16_energy_drop_pct = 30.90%` (exact match), `f16_capsule_max_pen_mm = 0.0000`
  - `flesh_100p_bench --json`: `resident_m4_lod_crowd = 0.795 ms`, `resident_dual16_parity_f29`: heavy `0.897 mm`, lean `0.418 mm`, rigid `0.114 mm`
  - `moonshot_m6_muscles_bench --json`: `gpu_ts_p50_ms = 0.9925 ms`, `verdict = GO`, `38.41x` vs CPU
- **Fresh Zero-History `GAP_AUDITOR` Verdict:** **`SHIP` (`0 P0 / 0 P1 / 0 remaining P2` after closing P2-1 & P2-2)**

## Amdahl Wave Execution Timeline
- **S0 (Serial Spine):** Real `nedo_weights_v2.bin` `f16` range audit (`max_abs = 1.156`, `0.082%` subnormals) + `lib.rs` exports + `create_headless_device` opt-in `SHADER_F16`.
- **Wave 1 (4 Disjoint Zero-Cargo Artisans in Parallel):**
  - `W1`: `nedo_v2_gemm_f16.wgsl`, `nedo_gpu.rs`, `tests/nedo_v2_gpu.rs`, `examples/nedo_v2_gpu_bench.rs`
  - `W2`: `cloth_lod_wrap.wgsl`, `cloth_lod_gpu.rs`, `tests/cloth_lod_gpu.rs`
  - `W3`: `muscles_gpu.rs`, `flesh_gpu.rs`, `flesh_resident.wgsl`, `tests/crowd_100p_pipeline_gpu.rs`
  - `W4`: `crowd_100p_60fps_bench.rs`, `flesh_100p_bench.rs`, `moonshot_m6_muscles_bench.rs`
- **Audit + Live v1 Gate:** Fresh static `GAP_AUDITOR` returned `SHIP` (`0 P0 / 0 P1 / 6 P2`); live v1 caught Metal `TimestampBracket` concurrent elision (`0.000 ms`), 4-sweep capsule residual (`0.31 mm` hero), and `BN=64` idle lanes / `25.2 MB` `tmp_mlp` SLC spill.
- **Wave 2 (3 Disjoint 150% Kintsugi + Moonshot Artisans in Parallel):**
  - `R1`: `BM=64, BN=32, BK=32` exact-tile `SHADER_F16` GEMM (`6,144 B` SRAM, 3 entry points) + `3.15 MB` SLC-resident `vec4<f16>` `tmp_mlp` + 16-sweep early-out capsule SDF + `upload_capsules` validation.
  - `R2`: Shared `PERSON_READ_CTRL_BYTES`, `gpu_muscles_attached` assert, `read_last_wrap_gpu_ms` `n_wrap==0` guard, 32-sweep early-out capsule SDF + `max(goal_r, 0.0)`.
  - `R3`: Replaced `TimestampBracket` with summed per-pass real hardware timestamps, strict GPU+Wall 60 FPS gate, repo-relative `weights_path`.
- **Root-Cause Closure + Final Audit:** Restored per-frame `reset_log_scale = true` + added `clamp(..., MIN_LOG_SCALE, 10.0)` in `nedo_pool_scale` (fixing cross-frame `log_scale` overflow), closed `P2-1` in `nedo_v2_gpu_bench.rs` & `P2-2` in wave docs, re-ran full `--release --locked` verification (`21/21 PASS`, `meets_60fps_16_67ms: true`) + final fresh `GAP_AUDITOR` (`SHIP: 0 P0 / 0 P1`).
