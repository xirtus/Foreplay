# State — `metal-simd-crowd` Moonshot

- **Branch:** `gemini/moonshot-metal-f16` (off `origin/gemini/instinct-crowd-gpu-w13` @ `c52e86131`)
- **Hardware:** Apple M5 (10 GPU cores, `MTLGPUFamilyApple10=1`, Metal 4, macOS `27.0.1`, 16 GB RAM)
- **Kill Gate:** `100style_cmu (256)` @ `N=10,000`: `gpu_p50 <= 0.60 ms` AND `mean_deg <= 1.50°`
- **Status:** **PASS — SHATTERED `0.60 ms` (`0.2503 ms` `f16_out` / `0.2528 ms` `f32_out`, `7.25×` vs measured `1.8157 ms`, `9.0×` vs prior `2.251 ms`)**

## Verified Delta Table (`N = 10,000`, Apple M5 Metal)

| Model | Baseline `wgpu` `Fp16Packed` | Winner Metal 4 `matmul2d` (`bench_instinct_crowd_metal4`) | Speedup | Parity (64 agents) | Gate |
| --- | ---: | ---: | ---: | --- | --- |
| `100style_cmu (256)` `f16_out` | `1.8157 ms` | **`0.2503 ms`** (`min=0.2411`, `p99=0.2670 ms`) | **`7.25×`** | `err=0.00718`, `mean=0.031°`, `max=0.622°` | **PASS** |
| `100style_cmu (256)` `f32_out` | `1.8157 ms` | **`0.2528 ms`** (`min=0.2423`, `p99=0.2758 ms`) | **`7.18×`** | `err=0.00545`, `mean=0.031°`, `max=0.582°` | **PASS** |
| `v4_master (512)` `f16_out` | `5.6786 ms` | **`0.7110 ms`** (`min=0.6926`, `p99=0.9919 ms`) | **`7.99×`** | `err=0.02182`, `mean=0.064°`, `max=1.476°` | 512 > 0.60 |
| `v4_master (512)` `f32_out` | `5.6786 ms` | `1.0998 ms` (`min=0.9840`, `p99=1.3800 ms`)\* | `5.16×` | `err=0.02176`, `mean=0.064°`, `max=1.498°` | 512 > 0.60 |
| `v6_apex (512)` `f16_out` | `5.7967 ms` | `0.8872 ms` (`min=0.7082`, `p99=1.1769 ms`)\* | `6.53×` | `err=0.23889`, `mean=0.109°`, `max=5.138°` | 512 > 0.60 |
| `v6_apex (512)` `f32_out` | `5.7967 ms` | `0.9024 ms` (`min=0.8843`, `p99=1.3228 ms`)\* | `6.42×` | `err=0.22926`, `mean=0.109°`, `max=5.119°` | 512 > 0.60 |

\*Earlier `m4_final` sweep recorded `0.7224 ms` (`p99=0.7589 ms`) on `v4_master` `f32_out` and `0.7146 ms` (`p99=0.7519 ms`) on `v6_apex` `sg2`.

Extended `256`-agent parity (`bench_instinct_crowd_metal4`):
- `100style_cmu (256)`: `f16_out` `0.031° / 0.778°`, `f32_out` `0.030° / 0.783°`
- `v4_master (512)`: `f16_out` `0.067° / 4.024°`, `f32_out` `0.066° / 3.785°`
- `v6_apex (512)`: `f16_out` `0.128° / 5.138°`, `f32_out` `0.127° / 5.119°`

## Hard Rules Verified
- `crates/foreplay-render/src/instinct_crowd_gpu.rs`: untouched (`#![forbid(unsafe_code)]`, 4/4 tests passing).
- `crates/foreplay-render/src/lib.rs`: untouched.
- `Cargo.toml` / `Cargo.lock`: untouched (zero new crates; `Metal.framework` + `libobjc` linked directly on `target_os = "macos"`).
- `probe_wgpu_moonshot.rs`: temporary falsification probe (removed before commit; numbers logged in `MOONSHOT_BLUEPRINT.md` and `GRAVEYARD.md`).
- PR `#1155` opened on `gemini/moonshot-metal-f16`; audit P1 + minor hardening applied (RAII `ObjcOwned`/`AutoreleasePool`, per-iteration autorelease pools, nil checks, strict `FPINST03` validation, `aarch64`-only `cfg`, non-zero exit on `FAIL`, corrected `BASELINE.md` FLOPs).

## Reproduction Commands
```bash
cargo run -p foreplay-render --release --example bench_instinct_crowd_gpu
cargo run -p foreplay-render --release --example bench_instinct_crowd_metal4
cargo test -p foreplay-render --release --example bench_instinct_crowd_gpu
```
