# Trajectory Note: MaxValue Wave 2 — `2.13×` `1080p` Speedup (`367,883` tris) & `PLOC++` Real-Scene Victory (`0.9864×`)

- **Date:** 2026-12-25
- **Skills:** `/maxvalue`, `/kintsugi`, `/fpdev`
- **Ledger:** `docs/maxvalue/rays-house/VALUE_LEDGER.md`
- **Review HTML:** `docs/amok/rays-house/live_wire_review.html`

## Actions & Observations (`repaired: true`)
1. **Serial build safety:** Switched strictly to single-process `cargo -j 4` on shared `target/` (avoiding parallel `--release` RAM pressure after earlier server restart).
2. **`gpu_hploc.rs` leaf collapse verified (`4/4 PASS, 0 warnings`):**
   - `Uniform-256`: `13.6617` (`0.8669×`, `505` nodes vs Turbo `15.7585`).
   - `Shell-4096`: `24.6726` (`0.9528×`, `8191 → 5057` nodes vs Turbo `25.8948`).
   - `Mixed-4096`: `22.4262` (`0.8033×`, `8175` nodes vs Turbo `27.9191`).
   - **Real Fernbank 4,096 tris:** `1.0551× →` **`0.9864×` (`delta = -0.18` — beats Turbo!)**.
3. **Visual catch & repair (`rt_proving_ground.rs`):** First `mv_w2` capture revealed that `RayPipeline`'s primary G-buffer path renders alpha-blended billboard quads (mist/rainbow/flame cards) as solid opaque squares. Removed those unblended quads while keeping the 3D `shore_hearth` campfire (stones, glowing charcoal embers, driftwood logs, warm orange point light), sculpted 64-col waterfall chutes, 7 plunge-boil foam cushions, `128×128` MatSynth zones, and `cook_rock_recipe` mossy boulders.
4. **Clean `mv_w2_clean` `1920×1080` capture verified visually via `read_file`:**
   - `Baseline`: `min=101.14ms`, `p50=103.48ms`, `p95=108.14ms`, `luma=0.1531` (`367,883` tris).
   - `Moonshot`: `min=46.77ms`, **`p50=48.51ms`, `p95=49.62ms` (`2.13×` faster!)**, `luma=0.1837`, `skip=93.84%` (`345,727` rays), `HDR MAE=0.03677`, `SMS bright=64/64`, `all_passed=true`.

## Verifier Gates (`passed: true`)
- `cargo test --release -j 4 -p foreplay-render rays_house::gpu_hploc -- --nocapture` -> `4 passed; 0 failed; 0 warnings`.
- `cargo run --release -j 4 -p foreplay-player --bin fernbank_island -- --rt-ab-moonshots docs/amok/rays-house/assets/captures/mv_w2_clean` -> `all_passed=true`, `speedup_p50=2.13x`.
