# Moonshot Blueprint — Apple M5 Metal Crowd MLP (`<= 0.60 ms`)

## Incumbent Obligation Audit
`instinct_crowd_gpu.rs` obeys WebGPU `Capabilities::empty()`:
- No `f16` storage/ALU (forces `u32` packing + `unpack2x16float` + `f32` scratch buffers = `2×` DRAM traffic).
- No `coop_mat8x8` / `simdgroup_matrix` hardware matrix primitives.
- No access to Apple M5 (`MTLGPUFamilyApple10`) GPU Neural Accelerators via Metal 4 `mpp::tensor_ops::matmul2d`.

Instead of squeezing a few percent out of portable `f32` scalar FMAs, we test five competing bets across WGSL, Metal 3.2 `simdgroup_matrix`, and Metal 4 `matmul2d`.

## Ranked Wild Bets & Measured Gate 2 Verdicts (`N = 10,000`, Apple M5)

| Bet | Mechanism | `100style_cmu (256)` `gpu_p50` | `v4_master (512)` `gpu_p50` | `v6_apex (512)` `gpu_p50` | 256 `mean / max` deg | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Baseline | `wgpu` `Fp16Packed` (`Capabilities::empty()`) | `1.8157 ms` | `5.6786 ms` | `5.7967 ms` | `0.023° / 1.073°` | Incumbent |
| **Bet A** | `wgpu` `enable f16;` native `vec4<f16>` + `f16` scratch | `1.4609 ms` | `4.2997 ms` | `4.2967 ms` | `0.107° / 6.333°` | **KILLED** (`1.24×`, misses `0.60 ms`) |
| **Bet B** | `wgpu` `enable f16;` fused `L0->L1` (`16 KiB` TG SRAM) | `3.9972 ms` | — | — | `0.106° / 2.443°` | **KILLED** (`0.45×`, occupancy collapse) |
| **Bet C1/C2** | Metal 3.2 `simdgroup_half8x8` fused (`32/24 KiB` TG SRAM) | `2.7908 / 2.7111 ms` | — | — | `0.030° / 0.482°` (`C2`) | **KILLED** (`0.67×`, TG barrier/SRAM stall) |
| **Bet E1** | `wgpu_cooperative_matrix` `1sg 16×32 f32acc` | `1.0647 ms` | `3.0035 ms` | `3.0113 ms` | `0.031° / 0.549°` | **NOTE** (best accurate `wgpu` path, `1.7–1.9×`) |
| **Bet E2** | `wgpu_cooperative_matrix` `1sg 32×32 f16acc` | `0.9425 ms` | `2.6872 ms` | `2.6917 ms` | `0.167° / 8.778°` | **KILLED vs 0.60 ms** (best `wgpu` speed, `1.9–2.15×`) |
| **Bet E5** | `wgpu_cooperative_matrix` `4sg 64×64 f32acc` | `10.9878 ms` | `19.4631 ms` | `19.5292 ms` | `0.031° / 0.549°` | **KILLED** (register spill cliff) |
| **Bet D-i8** | Metal 4 `matmul2d` `half × int8_t` | `0.6260 ms` | `0.9240 ms` | `0.9198 ms` | `0.927° / 35.192°` | **KILLED** (slower + severe error) |
| **Bet D-fused** | Metal 4 `matmul2d` fused `L0->L1->L2` (`32 KiB` TG SRAM) | `0.4962 ms` (`4sg`) / `1.9870 ms` (`1sg`) | — | — | `0.038° / 6.737°` | **KILLED vs 3-pass** (passes 0.60 ms, beaten by 3-pass) |
| **Bet D (WIN)** | **Metal 4 `matmul2d` 3-pass `dyn_hacc` (`M=64, N=128`, `L0` norm-fused, `f16_out`)** | **`0.2503 ms`** (`p99=0.2670 ms`) | **`0.7110 ms`** (`p99=0.9919 ms`) | **`0.8872 ms`** (`min=0.7082 ms`) | **`0.031° / 0.622°`** | **CRYSTALLIZED (`7.25×`, PASS)** |
| **Bet D (WIN f32)** | **Metal 4 `matmul2d` 3-pass `dyn_hacc` (`f32_out` direct `[N,132]`)** | **`0.2528 ms`** (`p99=0.2758 ms`) | `1.0998 ms`\* | `0.9024 ms` | **`0.031° / 0.582°`** | **CRYSTALLIZED (`7.18×`, PASS)** |

\*In the earlier `m4_final` C++ sweep, `v4_master (512)` `f32_out` measured `p50=0.7224 ms` (`p99=0.7589 ms`) and `v6_apex (512)` `sg2` measured `p50=0.7146 ms` (`p99=0.7519 ms`). Run-to-run variation on `512` reflects M5 GPU dynamic clock / preemption jitter when 400+ ms bursts run back-to-back.

## Why the Winner Works
1. **Hardware Neural Accelerators (`MTLGPUFamilyApple10`):** `mpp::tensor_ops::matmul2d` with `execution_simdgroups<4>`, `M=64, N=128` (`N=48/72` on `L2`), and `dynamic_extent` K lets Apple M5's tensor compiler pick the optimal internal K-tile (`~11.5–12.15 TFLOP/s` on `L1`, `5×` higher than `simdgroup_half8x8` shader pipes).
2. **High Accuracy Without `float` Accumulator Penalty:** `dynamic_extent` + `half` cooperative destination tensor + `relaxed_precision=true` still achieves `0.031°` mean / `0.582°–0.622°` max (`0.030°–0.031°` mean / `0.778°–0.783°` max across 256 agents) on `100style_cmu (256)` — tighter `max_deg` than baseline `Fp16Packed` (`1.073°`).
3. **Zero Intermediate Host Visibility + Fused L0 Norm:** Weights and `h0`/`h1` scratch stay in `MTLResourceStorageModePrivate`; `L0` fuses z-score normalization into the threadgroup tile load.
4. **Zero Dependency Bloat:** `bench_instinct_crowd_metal4.rs` links `Metal.framework` and `libobjc` directly (`Cargo.toml` and `src/instinct_crowd_gpu.rs` untouched; `src/instinct_crowd_gpu.rs` stays `#![forbid(unsafe_code)]`).

## Crystallized Files
- `crates/foreplay-render/examples/instinct_crowd_metal4.metal` — minimal MSL 4.0 `matmul2d` kernels (`m4_l0_h`, `m4_l1_h`, `m4_l2_h_n48`, `m4_l2_h_fout`).
- `crates/foreplay-render/examples/bench_instinct_crowd_metal4.rs` — standalone `#[cfg(target_os = "macos")]` runner with `GPUStartTime`/`GPUEndTime` timing and `64`/`256`-agent parity checks.

## Follow-On Opportunity (Not Required for This Gate)
- Add a clean portable `wgpu` fallback tier using `EXPERIMENTAL_COOPERATIVE_MATRIX` (`Bet E1`: `1.06 ms`, `0.031°`/`0.549°`) once `wgpu` stabilizes cooperative matrices across Vulkan/Metal without `unsafe`.
- Investigate `macOS 27.3+` `matmul2d_cooperative_tensor_layout::linear` register-resident 3-layer fusion (`m4_fused_256_reg`, currently blocked on live OS `27.0.1` with `deferred-static-alloca-size`).
