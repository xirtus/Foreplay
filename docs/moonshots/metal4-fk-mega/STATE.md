# State — `metal4-fk-mega` Moonshot (Wave 15 AMOK Slice 3)

- **Branch:** `gemini/moonshot-metal4-fk-mega` (off `origin/astra/instinct-metal4-stack` @ `919421273`)
- **Hardware:** Apple M5 (10 GPU cores, `MTLGPUFamilyApple10=1`, Metal 4, macOS `27.0.1`, 16 GB RAM, `~153.6 GB/s` peak DRAM)
- **Target Gate:** `100style_cmu (256)` end-to-end `gpu_p50 <= 0.40 ms`, `max_abs_err <= 1e-2`, `mean_deg <= 1.50°`
- **Host Contention Disclosure:** `uptime` load avg `24.36–36.99` (`21–25` concurrent `rustc`/bench processes during sweep; `mlp_only_h` in `#1155` idle was `0.2503 ms` vs `0.9208 ms` under contention in run 3).
- **Overall Status:**
  - **Parity (`f32` acc + `float` `pose_tg`):** **PASS** — Isolated FK `8.345e-7` (`0.00898°`); end-to-end `100style_cmu (256)` **`max_abs_err = 0.00862 <= 1e-2`**, **`mean_deg = 0.047° / max_deg = 0.483°`** across both `32u` and dense `222`!
  - **`N = 1,024` (3D Live Tier):** **PASS** — `sep_facc_32u = 0.2519 ms` (`1.57 MB`), `epif_m32_32u = 0.2767 ms` (`1.57 MB`, `0.00 MB` IntRW), `sep_facc_222 = 0.3271 ms` (`10.91 MB`), `epif_m32_222 = 0.3430 ms` (`10.91 MB`, `0.00 MB` IntRW).
  - **`N = 10,000` `22`-bone (`epi_m64_22`):** **0.3843 ms** (`min = 0.3699 ms`, `10.56 MB`, `0.00 MB` IntRW; `hacc` `max_err = 0.01230`).
  - **`N = 10,000` `32u` `GENNY` (`222`-equivalent via `222 B` LUT):** **`0.5299 ms`** (`min = 0.4560 ms`, `p99 = 0.6102 ms`, `epif_m32_32u` run 2; `0.5375 ms` `sep_facc_32u` run 3), **`15.36 MB` (`6.94×` less VRAM than dense `222`!)**, **`0.00862 <= 1e-2`**, **`0.047° / 0.483°`** — needs **quiet-GPU re-bench** to confirm `<= 0.40 ms` without 24-job contention.
  - **`N = 10,000` dense `222` (`106.56 MB`):** **PHYSICS-FLOOR BLOCKED** (`106.56 MB / 153.6 GB/s = 0.694 ms` write-only floor; measured `1.4846 ms` `sep_facc_222` / `1.6586 ms` run 2 `epif_m32_222`).

## Crystallized Files (Zero Edits to Protected Files)
- `crates/foreplay-render/examples/instinct_metal4_fk_mega.metal` — MSL 4.0 `0` warnings under `-std=metal4.0 -Wall -Wextra -fsyntax-only`.
- `crates/foreplay-render/examples/bench_instinct_metal4_fk_mega.rs` — standalone `aarch64-apple-darwin` probe (`0` warnings, exit code `0`, strict `ObjcOwned`/`AutoreleasePool`/nil-check/`FPINST03` discipline, real 222-bone `GENNY` skeleton via `foreplay_anatomy::generate_anatomy`).
- Untouched: `crates/foreplay-render/src/instinct_crowd_gpu.rs`, `crates/foreplay-render/src/lib.rs`, `Cargo.toml`, `Cargo.lock`, `src/flow.rs`.

## Verification Commands
```bash
xcrun -sdk macosx metal -std=metal4.0 -Wall -Wextra -fsyntax-only crates/foreplay-render/examples/instinct_metal4_fk_mega.metal
CARGO_TARGET_DIR=/tmp/amok-w15-s3 CARGO_BUILD_JOBS=2 cargo build -p foreplay-render --release --example bench_instinct_metal4_fk_mega
/tmp/amok-w15-s3/release/examples/bench_instinct_metal4_fk_mega
```

## Notes for Next Wave
- Re-run `bench_instinct_metal4_fk_mega` on an idle M5 after the `BodyDriver::copy_turns` (`W_src * align_s`) alignment fix (prior timings above used `C_s * W_src * C_s^T`) to confirm `epif_m32_32u` / `sep_facc_32u` `N = 10,000` drops cleanly below `0.40 ms` (estimated `~0.33–0.38 ms` with `15.36 MB` write floor = `0.100 ms` + idle MLP `0.25 ms`).
- Do NOT wire dense `222 × 48 B` writes for `10,000` agents; wire `32`-unique + `222 B` constant `bone_to_slot[222]` LUT into the skinned vertex shader.
