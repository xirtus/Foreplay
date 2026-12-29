# Graveyard — Killed Bets (`metal4-fk-mega`)

Every dead end is logged with measured numbers and root cause so future waves do not re-walk it.

## 1. Branchless `mat3_nlerp` Replacing `mat3_slerp` (Spine Blend)
- **Measured error (`isolated FK parity`, 64 agents):** `max_abs_err = 1.381e-2`, `mean_deg = 0.01164°`, `max_deg = 0.75381°` (vs `mat3_slerp`: `max_abs_err = 8.345e-7`, `mean_deg = 0.00898°`, `max_deg = 0.06853°`).
- **Root cause:** For synthetic/extreme adjacent spine twists at `t = 0.2 / 0.8`, `nlerp` deviates up to `0.75°` from `body.rs`'s `slerp`, breaking the `<= 1e-4` isolated FK parity gate.
- **Action:** Restored exact shortest-arc `mat3_slerp` while keeping `O(log D)` pointer jumping (`3` / `4` hops).

## 2. `half` Accumulator (`hacc`) & `half` `pose_tg` for End-to-End `3×4` Affine Parity
- **Measured error (`100style_cmu 256`, 64 agents):**
  - `base_sep_*` (`hacc` -> `f32` out): `max_abs_err = 0.01475`, `0.049°–0.058° / 0.587°`.
  - `comp_h_*` (`hacc` -> `f16` out): `max_abs_err = 0.01605`, `0.050°–0.058° / 0.637°`.
  - `epi_m64_*` / `epi_m32_32u` (`hacc` -> `half` `pose_tg`): `max_abs_err = 0.01229–0.01230`, `0.048°–0.056° / 0.544°`.
  - `epif_m64_*` (`facc` -> `half` `pose_tg`): `max_abs_err = 0.01229–0.01230`, `0.048°–0.056° / 0.544°`.
- **Root cause:** `half` accumulation / `half` `pose_tg` truncation (`~5e-4` rounding on ortho6d vectors) propagates through the 6-joint kinematic chain lever arm (`Spine1 -> LeftHand`) and exceeds `1e-2` (`0.0123–0.0161`).
- **Action:** Switched `L0/L1/L2` to `float` cooperative accumulators (`relaxed_precision = false`) AND `M = 32` `threadgroup float pose_tg[32 * 132]` (`16.5 KiB + 6.0 KiB = 22.5 KiB <= 32 KiB`), dropping end-to-end `max_abs_err` to **`0.00862 <= 1e-2`** (`0.047° / 0.483°`).

## 3. Dense `10,000 × 222 × 48 B` Skin Palette Under `<= 0.40 ms` Target
- **Measured (`N = 10,000`, `100style_cmu 256`):** `base_sep_222 = 1.5493 ms`, `comp_h_222 = 1.4655 ms`, `sep_facc_222 = 1.4846 ms`, `epi_m64_222 = 1.8249 ms`, `epif_m32_222 = 2.1719 ms` (`1.6586 ms` in run 2).
- **Root cause:** **Fundamental DRAM bandwidth floor.** Writing `10,000 × 222 × 48 B = 106.56 MB` takes at least `106.56 MB / 153.6 GB/s = 0.694 ms` at 100% theoretical peak Apple M5 LPDDR5X write bandwidth — physically impossible to fit inside `<= 0.40 ms`.
- **Action:** Use dense `222` only for `N = 1,024` (`10.91 MB`, **`0.3271 ms` `sep_facc_222` / `0.3430 ms` `epif_m32_222`** — both **PASS**!), and use **`32`-unique `GENNY` + `222 B` `u8` LUT** (`15.36 MB`, `6.94×` smaller, bit-identical) for `N = 10,000`.

## 4. `v4_master (512)` Under `<= 1e-2` Affine Error & `<= 0.40 ms`
- **Measured:** `N = 1,024`: `0.4038–0.5228 ms`, `max_abs_err = 0.02205` (`0.103° / 1.640°`); `N = 10,000`: `0.8998–1.5305 ms` (`22`/`32u`), `1.8770–2.5287 ms` (`222`).
- **Root cause:** `512`-wide `L1` has `4×` more FLOPs than `256` and `f16` input quantization across `512` inner products yields `0.022` affine error even with `f32` accumulators (`mean_deg` stays excellent at `0.103°`).

## 5. `GennyFkMeta` Unaligned `parent22: [i32; 22]` (Debug Catch)
- **Failure:** Initial isolated FK parity returned `max_abs_err = 2.656`, `mean_deg = 84.67°`.
- **Root cause:** Rust `[i32; 22]` (`88 B`) placed `[f32; 4]` at offset `88`, while MSL aligned `float4` to `96` (`8`-byte shift across the entire struct).
- **Action:** Padded `parent22` to `[i32; 24]` (`96 B`) with `#[repr(C, align(16))]` and `const _: () = assert!(size_of::<GennyFkMeta>() == 4112);`, dropping isolated FK error straight to `8.345e-7`.
