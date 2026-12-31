# Baseline — 10,000-Agent Instinct Crowd MLP on Apple M5 Metal

## Target Platform & Hardware
- Host: MacBook Pro (`Mac17,2`), **Apple M5** (10 GPU cores, `MTLGPUFamilyApple10=1`, Metal 4, 16 GB unified memory).
- OS: macOS `27.0.1` (`26A434`), Xcode SDK `MacOSX27.3.sdk`, Metal toolchain `32023.928`.
- Graphics stack: `wgpu 30.0.2` / `naga 30.0.2` / `wgpu-hal 30.0.2` (Metal backend) and native `Metal.framework` (`MTLLanguageVersion4_0`).
- `wgpu 30.0.2` adapter capabilities measured on Apple M5:
  - `SHADER_F16`: `true`
  - `SUBGROUP`: `true`
  - `SUBGROUP_BARRIER`: `true`
  - `EXPERIMENTAL_COOPERATIVE_MATRIX`: `true` (`8×8`: `F32×F32->F32`, `F16×F16->F16`, `F16×F16->F32`)
  - `TIMESTAMP_QUERY`: `true`

## Problem Size & Compute Floor (`N = 10,000`)
- Network topology: 3-layer SiLU MLP `18 -> H -> H -> 132` (`22` body joints × `6D` ortho6d).
- `100style_cmu (256)`: `2.0787 GFLOPs` unpadded (`L0=0.0922`, `L1=1.3107`, `L2=0.6758`), `FP16` weights-only `203.0 KiB` (`209.2 KiB` full packed model, L1/L2 resident).
- `v4_master (512)` / `v6_apex (512)`: `6.7789 GFLOPs` unpadded (`L0=0.1843`, `L1=5.2429`, `L2=1.3517`; `6.9018 GFLOPs` with `L2` padded to `144`), `FP16` weights-only `662.0 KiB` (`673.2 KiB` full packed model).
- Kill gate: `gpu_p50 <= 0.60 ms` on `100style_cmu (256)` at `N = 10,000` AND `mean_deg <= 1.50°` vs `f32` CPU reference.

## Measured Incumbent Baseline (`bench_instinct_crowd_gpu`, portable WGSL `Capabilities::empty()`)
Measured on this Apple M5 with `CARGO_TARGET_DIR=/tmp/moonshot-metal-f16 cargo run -p foreplay-render --release --example bench_instinct_crowd_gpu` (5 warmup + 15 timed, `TIMESTAMP_QUERY=true`):

| Model | Format | Model KiB | `gpu_p50` | `gpu_p99` | Layer Split (ms) | `wall_p50` | `max_err` | `mean_deg` | `max_deg` | Gate |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `100style_cmu (256)` | `Int8RowScaled` | 107.2 | 3.8331 ms | 4.3564 ms | `0.235 / 2.194 / 1.398` | 4.1669 ms | 0.12704 | 0.961° | 17.985° | FAIL |
| `100style_cmu (256)` | `Fp16Packed` | 209.2 | **1.8157 ms** | 1.8453 ms | `0.149 / 1.003 / 0.668` | 2.1284 ms | 0.00458 | **0.023°** | **1.073°** | FAIL |
| `v4_master (512)` | `Int8RowScaled` | 341.2 | 12.2332 ms | 12.7644 ms | `0.475 / 8.914 / 2.803` | 12.5312 ms | 0.53407 | 3.840° | 86.455° | FAIL |
| `v4_master (512)` | `Fp16Packed` | 673.2 | **5.6786 ms** | 5.7482 ms | `0.300 / 4.044 / 1.332` | 5.9903 ms | 0.01516 | **0.049°** | **1.070°** | FAIL |
| `v6_apex (512)` | `Int8RowScaled` | 341.2 | 12.2190 ms | 12.5335 ms | `0.462 / 8.868 / 2.800` | 12.5401 ms | 6.14423 | 8.395° | 175.251° | FAIL |
| `v6_apex (512)` | `Fp16Packed` | 673.2 | **5.7967 ms** | 6.1593 ms | `0.308 / 4.093 / 1.342` | 6.0805 ms | 0.20404 | **0.096°** | **3.876°** | FAIL |

Prior commit `c52e86131` reference numbers (`100style_cmu` `Fp16Packed` = `2.251 ms`, `v4_master` = `5.758 ms`, `v6_apex` = `5.737 ms`).
Note: `Int8RowScaled` fails both latency and angular parity (`mean_deg` up to `8.4°`, `max_deg` up to `175°`).

## Stop-Loss & Constraints
- Keep `crates/foreplay-render/src/instinct_crowd_gpu.rs` `#![forbid(unsafe_code)]` and untouched as the portable fallback.
- Do not modify `crates/foreplay-render/src/lib.rs` or `Cargo.toml`.
- Keep native Metal 4 (`unsafe`) isolated inside a standalone `#[cfg(target_os = "macos")]` example.
