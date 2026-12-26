# Trajectory Note: MaxValue/Megawave/AMOK Wave 3 — `14.5×` Firefly Fix (`RMSE 0.485 → 0.089`), `-281` Dead LOC, `2.50×` `1080p` Speedup

- **Date:** 2026-12-25
- **Skills:** `/maxvalue`, `/megawave`, `/amok`, `/kintsugi`
- **Plan:** `docs/megawaves/rays-house-wave3/MEGAWAVE_PLAN.md`
- **Review HTML:** `docs/amok/rays-house/live_wire_review.html`

## Root Cause & Fix (`repaired: true`)
- Diagnosed `HDR max_abs = 447.08` (`RMSE = 0.4851`) in `mv_w2_clean`: `baseline.max_luma` was **`487.52`** (vs `moonshot.max_luma = 181.90`), caused by `1/d^2` near-field singularity on the `shore_hearth` campfire point light (`y + 0.78`, `intensity = 26.0`) directly adjacent to hearth stones/logs.
- Raised and softened the campfire point light (`y + 1.05`, `intensity = 10.0`, `radius = 18.0`) and pruned `281` dead billboard helper lines (`30 → 25` warnings) in `rt_proving_ground.rs`.

## Verifier Gate (`passed: true`, strictly serial `-j 4`)
- `cargo run --release -j 4 -p foreplay-player --bin fernbank_island -- --rt-ab-moonshots docs/amok/rays-house/assets/captures/amok_w3`:
  - `Baseline`: `p50=137.10ms`, `p95=141.94ms`, `luma=0.1504` (`367,883` tris, `1920×1080`)
  - `Moonshot`: `min=53.21ms`, **`p50=54.87ms` (`2.50×` faster!)**, `p95=78.85ms`, `luma=0.1820`, `skip=93.84%` (`345,711` rays)
  - `PLOC++`: **`0.9864×` (`delta = -0.18`)** · `SMS`: `gpu=true, bright=64/64`
  - **`HDR max_abs`: `447.08 → 30.91` (`14.5×` ↓)** · **`HDR RMSE`: `0.4851 → 0.0892` (`5.44×` ↓)** · **`HDR MAE`: `0.03619`** · `all_passed=true`.
