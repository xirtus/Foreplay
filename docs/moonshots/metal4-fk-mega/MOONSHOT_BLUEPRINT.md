# Moonshot Blueprint — Wave 15 Bet F (`metal4-fk-mega`)

## Problem
In PR `#1155`, Metal 4 `mpp::tensor_ops::matmul2d` evaluated `10,000` Instinct poses (`100style_cmu 256`) in `0.2503 ms` (`f16_out`) / `0.2528 ms` (`f32_out`) on an idle Apple M5, then wrote `5.28 MB` (`10,000 × 132 × 4 B`) to memory solely for FK skinning to read right back.

## Architecture & Bets Tested
All GPU stages stay in `MTLResourceStorageModePrivate` with zero CPU readback inside the timing loop (`20` warm + `60` timed, real `GPUStartTime`/`GPUEndTime`).

1. **SIMD-Shuffle `O(log D)` Pointer-Jumping FK (`fk22_simd`, `expand_genny32_simd`):**
   - 1 SIMDgroup (`32` lanes) per agent; `lanes 0..21` compute `ortho6d_to_mat3` in parallel and propagate the 22-joint Instinct hierarchy in **`3` rigid-monoid pointer-jumping hops** (`2^3 = 8 > depth22 = 6`).
   - All `32` lanes (`0..31`) simultaneously expand the **exact 32 unique linked `GENNY` slots** (`foreplay-motion/src/body.rs::GENNY`), apply exact shortest-arc quaternion `slerp` + `BodyDriver::copy_turns` rest alignment `W_src * align_s` (including forearm elbow-to-wrist, palm wrist-to-knuckle, and shin knee-to-ankle adjustments; unconstrained pre-comfort/pre-IK stage), and propagate rest-head positions in **`4` affine pointer-jumping hops** (`2^4 = 16 > depth32 = 13`).
   - Coalesced `float4` bursts stage through per-SIMDgroup `sg_buf[4][96]` (`6.0 KiB`) with explicit `simdgroup_barrier` guards on both sides of each loop iteration.
   - Dense `222` scatter maps `float4` index `w in [0, 666)` via exact unsigned division magic `(w * 43691u) >> 17 == w / 3` + `uchar bone_to_slot[224]`.

2. **Bet F1 — Fused L2 Epilogue -> `ortho6d -> 22-bone FK` (`epi_m64_22`, `epif_m32_22`):**
   - Eliminates `100%` of the `132`-float intermediate DRAM write+read (`10.56 MB -> 0.00 MB` @ 10k).
   - Runs two `NT = 72` `matmul2d` tiles (`cols 0..71` = joints `0..11`, `cols 72..131` = joints `12..21`) into `threadgroup` `pose_tg`.

3. **Bet F2 — Companion vs Same-Kernel `22 -> 222` Dense `GENNY` (`comp_h_222`, `epi_m64_222`, `epif_m32_222`, `sep_facc_222`):**
   - Companion path (`comp_h_222`) shares `2.88 MB` `half` `Private` buffer in the same `MTLComputeCommandEncoder`.
   - Same-kernel path (`epif_m32_222`) uses `0.00 MB` intermediate DRAM.

4. **Bet F3 — Wild Compact `32`-Unique `GENNY` Palette + `222 B` Constant LUT (`epi_m64_32u`, `epif_m32_32u`, `sep_facc_32u`):**
   - Since `190` of `222` `GENNY` bones have no independent rotation (`M_b == M_parent`), storing only the `32` unique `3×4` affines + a `222 B` `u8` indirection LUT cuts VRAM and DRAM write traffic by **`6.94×`** (`106.56 MB -> 15.36 MB` @ 10k, `10.91 MB -> 1.57 MB` @ 1,024) with **zero approximation error** (`0.0` difference on CPU self-check!).

5. **Bet F4 — FP32 Cooperative Tensor Accumulator + `float` `pose_tg` (`M = 32`):**
   - Keeping `half` weights/activations with `float` cooperative accumulators (`relaxed_precision = false`) and `threadgroup float pose_tg[32 * 132]` (`16.5 KiB + 6.0 KiB = 22.5 KiB <= 32 KiB`) cuts end-to-end affine `max_abs_err` from **`0.01475` / `0.01229` -> `0.00862`** (`<= 1e-2`!) and `max_deg` from **`0.637°` -> `0.483°`**.

## Key Measured Results (`100style_cmu (256)`, Apple M5)

| Tier | Variant | `gpu_p50` | `gpu_p99` | `min` | Out VRAM | IntRW | `max_err` | `mean / max deg` | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `N = 1,024` | `sep_facc_32u` | **`0.2519 ms`** | `0.2571 ms` | `0.2495 ms` | **`1.57 MB`** | `1.08 MB` | **`0.00862`** | **`0.047° / 0.483°`** | **WIN (3D live tier, PASS)** |
| `N = 1,024` | `epif_m32_32u` | **`0.2767 ms`** | `0.6099 ms` | `0.2727 ms` | **`1.57 MB`** | **`0.00 MB`** | **`0.00862`** | **`0.047° / 0.483°`** | **WIN (zero-DRAM, PASS)** |
| `N = 1,024` | `sep_facc_222` | **`0.3271 ms`** | `0.3384 ms` | `0.3189 ms` | `10.91 MB` | `1.08 MB` | **`0.00862`** | **`0.050° / 0.483°`** | **PASS (dense 222)** |
| `N = 1,024` | `epif_m32_222` | **`0.3430 ms`** | `0.7290 ms` | `0.3338 ms` | `10.91 MB` | **`0.00 MB`** | **`0.00862`** | **`0.050° / 0.483°`** | **PASS (dense 222, zero IntRW)** |
| `N = 10,000` | `epi_m64_22` (`hacc`) | **`0.3843 ms`** | `0.4694 ms` | `0.3699 ms` | `10.56 MB` | **`0.00 MB`** | `0.01230` | `0.056° / 0.544°` | Speed PASS, `max_err > 1e-2` |
| `N = 10,000` | `epif_m32_32u` (run 2) | `0.5299 ms` | `0.6102 ms` | `0.4560 ms` | **`15.36 MB`** | **`0.00 MB`** | **`0.00862`** | **`0.047° / 0.483°`** | Parity PASS; idle re-bench needed\* |
| `N = 10,000` | `sep_facc_32u` (run 3) | `0.5375 ms` | `0.7289 ms` | `0.5050 ms` | **`15.36 MB`** | `10.56 MB` | **`0.00862`** | **`0.047° / 0.483°`** | Parity PASS; idle re-bench needed\* |
| `N = 10,000` | `sep_facc_222` (run 3) | `1.4846 ms` | `1.6461 ms` | `1.3297 ms` | `106.56 MB` | `10.56 MB` | **`0.00862`** | **`0.050° / 0.483°`** | **Physics-floor blocked (`0.694 ms` min)** |

\*Measured under heavy concurrent host contention (`load avg 24.36–36.99`, `24` active jobs; `mlp_only_h` in the same run jumped from idle `0.2503 ms` in `#1155` to `0.9208 ms`).

## Integration Path (Follow-On PR)
- Pair `epif_m32_32u` (or `sep_facc_32u` for SLC-resident `<= 1,024` 3D batches) with a `222`-byte `uchar bone_to_slot[222]` constant lookup table in the skinned vertex shader (`M = palette[agent * 32 + bone_to_slot[bone]]`) to get exact 222-bone `GENNY` skinning at `6.94×` lower VRAM and DRAM bandwidth.
