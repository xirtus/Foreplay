# Graveyard — Killed Bets (`metal-simd-crowd`)

Every dead end is logged with measured numbers and root cause so future waves do not re-walk it.

## 1. Bet A — `wgpu` `enable f16;` Native `vec4<f16>` Unfused
- **Numbers (`N=10,000`):** `100style_cmu (256)` `1.4609 ms` (`L0=0.271, L1=0.694, L2=0.497`, `mean=0.107° max=6.333°`); `v4_master (512)` `4.2997 ms`; `v6_apex (512)` `4.2967 ms`.
- **Root cause:** Only `1.24×–1.35×` faster than `Fp16Packed` (`1.816 ms`), still `2.4×` above the `0.60 ms` kill target, and worsens `max_deg` from `1.073°` to `6.333°` while dropping `Capabilities::empty()` portability.

## 2. Bet B — `wgpu` `enable f16;` Fused `L0 -> L1` (`16 KiB` `var<workgroup>`)
- **Numbers (`100style_cmu (256)`):** `3.9972 ms` (`L01=3.510 ms, L2=0.487 ms`, `mean=0.106° max=2.443°`).
- **Root cause:** Putting 32 agents × 256 `f16` (`16 KiB`) inside a 32-thread workgroup collapsed GPU occupancy and surrendered the 2D agent-major output-row parallelism that keeps `L1` fast. `2.2×` slower than baseline.

## 3. Bet C1/C2 — Metal 3.2 `simdgroup_half8x8` Fused (`32 KiB` / `24 KiB` TG SRAM)
- **Numbers (`100style_cmu (256)`):** `C1` (`M=32`, `hacc`) `gpu_p50=2.7908 ms`, `max_err=0.01819`, `mean=0.141°`, `max=14.983°`; `C2` (`M=16`, `facc`) `gpu_p50=2.7111 ms`, `max_err=0.00547`, `mean=0.030°`, `max=0.482°`.
- **Root cause:** Single-pass fusion required `24–32 KiB` threadgroup SRAM per workgroup (1 WG/core occupancy cap on Apple Silicon's `32 KiB` limit) plus repeated `simdgroup_barrier` round-trips for bias+SiLU. Also, `simdgroup_half8x8` runs on shader pipes (`~4.5 TF/s` effective), not M5's Neural Accelerators.

## 4. Bet E2/E3/E4/E5/E6 — `wgpu_cooperative_matrix` (`coop_mat8x8<f16>`)
- **Numbers (`100style_cmu (256)`):**
  - `E1` (`1sg 16×32 f32acc`): `1.0647 ms` (`mean=0.031° max=0.549°`) — viable non-M5 `wgpu` option, misses `0.60 ms`.
  - `E2` (`1sg 32×32 f16acc`): `0.9425 ms` (`mean=0.167° max=8.778°`) — best pure-`wgpu` speed (`1.93×`), still misses `0.60 ms`.
  - `E3` (`4sg 32×64 f32acc`): `1.5287 ms` — slower than `E1` (`1sg`).
  - `E4` (`4sg 64×64 f16acc`): `1.0501 ms` — slower than `E2` (`1sg`).
  - `E5` (`4sg 64×64 f32acc`): `10.9878 ms` (`v4`: `19.4631 ms`) — catastrophic register spill.
  - `E6` (`4sg 64×64` TG-tiled `f16acc`): `1.4488 ms` — unnecessary TG SRAM traffic vs L1-resident direct `coopLoadT`.
- **Note:** `enable subgroups;` is rejected by Naga 30 (`not yet implemented in Naga`), though `lid.x >> 5u` / `workgroupBarrier()` work cleanly.

## 5. Bet D-i8 — Metal 4 `matmul2d` `half × int8_t`
- **Numbers:** `100style_cmu (256)` `0.6260 ms` (`mean=0.927° max=35.192°`); `v4_master (512)` `0.9240 ms` (`mean=3.646° max=96.057°`); `v6_apex (512)` `0.9198 ms` (`mean=8.180° max=175.890°`).
- **Root cause:** Slower than `half × half` (`0.250 ms` / `0.711 ms`) due to per-column `f32` dequantization epilogue + internal conversion overhead, and destroys angular parity without QAT.

## 6. Bet D-fused — Metal 4 `matmul2d` Fused Single-Pass (`32 KiB` TG SRAM)
- **Numbers (`100style_cmu (256)`):** `D1` (`1sg`, `M=32`) `1.9870 ms` (`mean=0.030° max=0.483°`); `D2` (`4sg`, `M=32`) `0.4962 ms` (`mean=0.038° max=6.737°`).
- **Root cause:** Beats `0.60 ms` with `4sg`, but `32 KiB` ping-pong threadgroup SRAM caps occupancy and loses `2×` to the clean 3-pass `MTLResourceStorageModePrivate` pipeline (`0.2503 ms`).

## 7. Bet D-linear-reg — Metal 4 `matmul2d_cooperative_tensor_layout::linear` (macOS 27.3 SDK)
- **Failure:** Offline `xcrun metal -std=metal4.0 -mmacosx-version-min=27.3` compiles, but live OS is `macOS 27.0.1` (`26A434`). PSO creation fails with `unsupported deferred-static-alloca-size function body`, and runtime `newLibraryWithSource:` on `27.0.1` lacks `matmul2d_cooperative_tensor_layout`.
- **Action:** Runtime compile via `newLibraryWithSource:` with `MTLLanguageVersion4_0` using `automatic` cooperative tensors + `tensor_inline` buffers compiles cleanly on `macOS 27.0.1` and hits `0.2503 ms`.
