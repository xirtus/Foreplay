# Wave 6 Value Ledger — `crowd-60fps-1058-1070` (`#1058` + `#1070`)

> **Portfolio Choice:** `EV = (5 × 5 × 5) / 1.5 = 83.33` · **PR Collision Check:** `0 / 17` open PR overlaps (`crates/foreplay-people/` isolated; `Cargo.toml`, `Cargo.lock`, `jiggle*.rs`, `attire.rs`, `wardrobe.rs`, `foreplay-showcase/`, `foreplay-render/` untouched).
> **Hardware Honesty Gate (`#958`):** All measured GPU timings below are live `--release --locked` runs on **Apple M5 (Metal) UMA**. Target x17 **RTX 3070 (8 GiB)** remains explicitly **unmeasured until x17 `#958`**.

## Shipped Outcomes vs. Wave 5 Baseline (`origin/master` @ `8829533fd`)

| Metric (100 simultaneous people) | Wave 5 Baseline | Wave 6 `f32_lod_20h_80w` | Wave 6 `f16_lod_20h_80w` | Wave 6 `f16_100p_hero_4r` | Delta |
|---|---:|---:|---:|---:|---|
| Active GPU Compute `ts_p50_ms` | `83.94 ms` (`11.9 FPS`) | `17.078 ms` (`58.6 FPS`) | **`14.123 ms` (`70.8 FPS`)** | `61.557 ms` (`16.2 FPS`) | **`5.94x` faster GPU** (`-69.82 ms`) |
| Full End-to-End `wall_p50_ms` | `~86+ ms` (`3` submits) | `18.704 ms` (`53.5 FPS`) | **`15.532 ms` (`64.4 FPS`)** | `63.416 ms` (`15.8 FPS`) | **Beats `16.67 ms` on BOTH GPU & Wall!** |
| `MovingMusclesBatchGpu` (`19,200` strands) | `0.996 ms` | `0.295 ms` | **`0.295 ms`** | `0.300 ms` | Steady-clock single-encoder boost |
| `ResidentFleshBatchGpu` (`1,843,900` verts, M4) | `0.973 ms` | `0.885 ms` | **`0.916 ms`** | `0.838 ms` | Includes GPU Pass 0 `res_pack_affines` |
| Hero Cloth (`NEDO0001`, 4 rounds) | `81.975 ms` (`100H`) | `15.691 ms` (`20H`) | **`12.709 ms` (`20H`)** | `60.056 ms` (`100H`, `1.36x`) | `1p`: `1.773 -> 0.410 ms` (**`4.32x`**) |
| Wrap Cloth (`80W` GPU skin-wrap + 17-cap SDF) | N/A | `0.219 ms` | **`0.194 ms`** | `0.000 ms` | **`2.4 us/person`** |
| Command Encoders / Queue Submits per Frame | `3` / `3` | `1` / `1` | **`1` / `1`** | `1` / `1` | Single-encoder, zero readback |
| Flesh Chained Host Upload (`B/frame`) | `360,048 B` | `4,848 B` | **`4,848 B`** | `4,848 B` | **`-98.7%` (`74.3x` cut)** |
| `NEDO0001` GEMM Weights Buffer | `454,304 B` | `454,304 B` | **`227,152 B`** | `227,152 B` | **`2.0x` smaller** (`f16` packed) |
| `NedoNetGpu` `tmp_mlp_buf` VRAM | `25.17 MB` | `25.17 MB` | **`3.15 MB`** | `3.15 MB` | **`8.0x` smaller** (SLC / L2 resident) |
| `NEDO0001` 4-Round Energy Drop (`t-shirt`) | `30.90%` | `30.90%` | **`30.90%`** | `30.90%` | Exact match (`dir max_err = 7.18e-4`) |
| `meets_60fps_16_67ms` (strict GPU + Wall + Finite) | `false` | `false` | **`true`** | `false` | **60 FPS barrier shattered** |

## Architecture Highlights
1. **Opt-In `SHADER_F16` Exact-Tile `NEDO0001` GEMM (`shaders/nedo_v2_gemm_f16.wgsl`, `src/nedo_gpu.rs`):**
   - Separate WGSL module (`enable f16;`), compiled ONLY when `NedoGemmPrecision::F16` is requested and `device.features().contains(SHADER_F16)`, with automatic FP32 fallback.
   - `BM=64, BN=32, BK=32` (`@workgroup_size(4, 16, 1)` = `64` threads, `4x2 vec4` register tile, `6,144 B` SRAM `<= 16,384 B`, `4/8` storage buffers) achieves **100% lane utilization** on all `out_d = 96` (`3` WGs) and `out_d = 384` (`12` WGs) layers.
   - Three entry points (`f32->f32`, `f32->f16`, `f16->f32`) keep `tmp_mlp` (`MLP_CHUNK_ROWS_F16 = 4,096`) in `vec4<f16>` (`3.15 MB`, `8x` smaller, 100% SLC/L2 resident) while bias, residual add, SiLU, and GELU execute strictly in `f32`.
2. **Crowd Cloth LOD Batch (`shaders/cloth_lod_wrap.wgsl`, `src/cloth_lod_gpu.rs`):**
   - Combines `n_hero` (`20`) full `NedoClothBatchGpu` people + `n_wrap` (`80`) single-dispatch GPU skin-wrapped + 32-sweep early-out 17-capsule SDF-clamped cloth (`5/8` SB, `0 B` SRAM).
   - Un-poses `Dressed::new` `-32 deg` dressing pose via `M_lbs_ref^{-1}` (with singular-blend fallback) and reads `MovingMusclesBatchGpu`'s GPU `BoneAffine` + `PersonReadCtrl` buffers zero-copy (`< 1e-4 m` dressing parity, `< 0.05 mm` animated walk+arms parity).
3. **Zero-Duplicate-Upload `MovingMuscles -> ResidentFlesh` Pass 0 (`shaders/flesh_resident.wgsl`, `src/flesh_gpu.rs`, `src/muscles_gpu.rs`):**
   - Pass 0 `res_pack_affines` (`4/8` SB, `0 B` SRAM) composes column-major `place_c0/c1/c2 * row-major BoneAffine`, writes authoritative `root_t` on `bi == 0`, and packs bit-for-bit `DualBone16` (`REL_SNORM16` + `RAW_F16` fallback), collapsing flesh host upload from `360,048 B/f` to `4,848 B/f` (`-98.7%`).
4. **Full-Stack Single-Encoder Proof & Verification (`examples/crowd_100p_60fps_bench.rs` + `flesh_100p_bench.rs` + `nedo_v2_gpu_bench.rs` + `moonshot_m6_muscles_bench.rs`):**
   - Closed `PARKING_LOT.md` #6 (`resident_dual16_parity_f29`: heavy `0.897 mm`, lean `0.418 mm`, rigid `0.114 mm`), added dynamic honest `hardware_note` across all 4 benchmarks, added `wall_p99_ms` to M6 muscles bench, and verified `21/21` GPU unit+integration tests + non-GPU build clean.
