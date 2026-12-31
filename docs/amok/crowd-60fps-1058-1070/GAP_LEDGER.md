# GAP LEDGER — Wave 6 (`crowd-60fps-1058-1070`)

```text
VERDICT: SHIP
TRUTH_CHECK: 14 VERIFIED | 0 PARTIAL | 0 UNVERIFIED | 0 FALSE_CLAIM
OPEN_GAPS: 0 P0 / 0 P1 / 0 P2  (deferred_to_parking_lot: 4)
MAX_POTENTIAL_DELTA: Converting NedoNetGpu h_buf/tmp_w/tmp_w2 to f16 + person-chunked execution + GPU capsule posing to push full 100p Hero cloth from 60 ms toward < 20 ms and validate x17 RTX 3070 (#958).
```

## Closed Gaps & Kintsugi Receipts (Wave 6)

| ID | Class | Severity | Status | Finding & Root-Cause Closure | Close Proof |
|---|---|---|---|---|---|
| G1 | `REALITY` | `P0` (caught live v1) | **CLOSED** | `TimestampBracket` dummy `ts_mark` passes had no buffer dependency on middle passes; Apple Metal scheduled them back-to-back (`ts_p50_ms = 0.000 ms`, false `meets_60fps = true` on `64 ms` mode). Deleted `TimestampBracket`; summed real per-pass hardware timestamps (`muscles + flesh + hero_cloth + wrap_cloth`) with strict `ts_p50_ms > 0.0 && ts_p50_ms < 16.67 && wall_p50_ms < 16.67`. | `crowd_100p_60fps_bench --json`: `f32_lod = 17.078 ms (false)`, `f16_lod = 14.123 ms (true)`, `f16_100p = 61.557 ms (false)`. |
| G2 | `REALITY` | `P0` (caught live v2) | **CLOSED** | Passing `reset_log_scale = false` across 40 frames in `crowd_100p_60fps_bench` let `nedo_pool_scale` accumulate `log_scale` unbounded (`exp(87)` -> `Inf`/`NaN`). Restored `reset_log_scale = true` per frame (matching `savile::nedo`) AND added upper clamp `clamp(..., MIN_LOG_SCALE, 10.0)` in `nedo_v2.wgsl:792`. | All 3 modes in `crowd_100p_60fps_bench --json` report `all_finite: true`. |
| G3 | `PARITY` | `P1` (caught live v1) | **CLOSED** | 4-sweep capsule SDF left `0.3136 mm` residual on overlapping torso+humerus capsules in `tests/cloth_lod_gpu.rs:244`. Added early-out `if (!hit) { break; }` + 16 sweeps (`nedo_v2.wgsl`) / 32 sweeps (`cloth_lod_wrap.wgsl`) + `max(goal_r, 0.0)` + `1e-6` guard. | `cargo test --release --locked -p foreplay-people --features gpu --test cloth_lod_gpu`: `2/2 PASS` (`< 0.05 mm`). |
| G4 | `PERF_FLOOR` | `P1` (150% sweep) | **CLOSED** | Initial `BN=64` `SHADER_F16` GEMM left 50% of WG 1 idle on all four `out_d=96` layers (25% waste) and spilled `25.17 MB` FP32 `tmp_mlp_buf` out of SLC/L2. Upgraded to `BM=64, BN=32, BK=32` (`6,144 B` SRAM, 100% lane utilization) + 3 entry points + `3.15 MB` `vec4<f16>` `tmp_mlp` (`MLP_CHUNK_ROWS_F16 = 4096`). | `crowd_100p_60fps_bench`: `f16_lod_20h_80w = 14.123 ms` GPU / `15.532 ms` Wall (`meets_60fps = true`); `nedo_v2_gpu_bench`: `1p = 0.410 ms` (`4.32x`), `100p = 59.804 ms` (`1.30x`), `30.90%` exact energy drop. |
| G5 | `REALITY` | `P2` (Audit #1) | **CLOSED** | `ResidentFleshBatchGpu::prepare_frame_from_gpu_affines` could silently freeze `thick_buf`/`tense_buf` if called without `attach_gpu_muscle_buffers`. Added explicit `assert!(self.n_strands == 0 || self.gpu_muscles_attached, ...)`. | Final `GAP_AUDITOR`: verified at `flesh_gpu.rs:943-946`. |
| G6 | `REALITY` | `P2` (Audit #2) | **CLOSED** | Ragged capsule slices starting with an empty person 0 bypassed length validation in `upload_capsules` & `upload_wrap_capsules`. Moved uniform-length validation loop ahead of `if n_caps == 0 { return 0; }` + added panic tests. | `nedo_v2_gpu` + `cloth_lod_gpu` ragged panic tests PASS. |
| G7 | `REALITY` | `P2` (Audit #3) | **CLOSED** | `CrowdClothLodBatchGpu::read_last_wrap_gpu_ms` returned `Some(0.0)` when `n_wrap == 0`. Added `if self.n_wrap == 0 { return None; }` + unit assertion. | `cloth_lod_gpu` `hero_only` test asserts `.is_none()`. |
| G8 | `REALITY` | `P2` (Audit #5) | **CLOSED** | Magic `288`/`18` `PersonReadCtrl` stride duplicated across `flesh_gpu.rs` & `cloth_lod_gpu.rs`. Consolidated into `muscles_gpu::{PERSON_READ_CTRL_BYTES, PERSON_READ_CTRL_VEC4S}` with compile-time layout assertions. | `10/10` GPU lib unit tests PASS. |
| G9 | `REALITY` | `P2` (Audit #6 & Final P2-1/P2-2) | **CLOSED** | Relative `weights_path` display in both `crowd_100p_60fps_bench.rs` and `nedo_v2_gpu_bench.rs` (zero `/Users/...` leaks in JSON), per-pass `hero_cloth_ts_p50_ms` / `wrap_cloth_ts_p50_ms` JSON breakdown, and updated wave docs to final `BM=64,BN=32,BK=32` / `6,144 B` SRAM spec. | Clean standalone JSON outputs verified zero absolute paths. |
