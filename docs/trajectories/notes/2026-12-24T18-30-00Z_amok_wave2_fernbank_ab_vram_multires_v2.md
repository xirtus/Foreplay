# Trajectory Note: AMOK Wave 2 — Real `1080p` Fernbank A/B, `4K -80.3%` VRAM, `MultiResHoloGrid16K` v2 (`2.27×` vs MLP), P0 Blackout Fix

- **Date:** 2026-12-24
- **Skills:** `/amok`, `/kintsugi`, `/moonshot`, `/cynic`
- **Review HTML:** `docs/amok/rays-house/live_wire_review.html`
- **Captures:** `docs/amok/rays-house/assets/captures/{w2_ab,w2_ab_fixed}/`

## Key Actions & Observations (`repaired: true`)
1. **W2-S1 (`fernbank_island --rt-ab-moonshots`):** Added live `1920×1080` A/B flags & PNG capture (`baseline_1080p.png`, `moonshot_1080p.png`, `diff_x8_1080p.png`, `ab_scorecard.json`) on Apple M5 Metal (`115,860` tris, `6` occluders).
   - **Caught P0 blackout bug:** `moonshot_1080p.png` rendered pitch black (`luma=0.0004`, `p50=291.99ms`, `RMSE=0.23209`) because `pathtracing_turbo.rs:1700` overwrote direct-lit `rh_trace_hdr` with near-black `rh_soma_out_rad` on `99.98%` skipped pixels, and `soma_hologram_rt.rs:2535` launched `32,400` workgroups reloading `16 KiB` (`518 MiB`/frame).
   - **Caught P1 real-scene `PLOC++` regression:** `SAH=18.401` vs `16.943` (`1.0860×` worse on 4,096 real Fernbank tris vs `0.8686` synthetic).
   - **Kintsugi repair:** Added preserve-direct composite mode (`u.blend_params.w > 0.5`) in `pathtracing_turbo.rs` + `8` pixels/thread (`512` px/WG) SRAM reuse in `soma_hologram_rt.rs` + wired in `pipeline.rs`.
   - **Re-measured after repair:** `moonshot` `p50=152.64ms` (`1.91×` faster than `291.99ms`), `luma=0.1946` (vs baseline `0.1971`), `HDR MAE=0.00407`, `RMSE=0.02982`. Remaining visual diff = 3 submerged pool occluders clamped to black by `.handbook`.
2. **W2-S2 (`pipeline.rs`):** `PackedPrevSurface16` (`64→16 B/px`), `PackedBounceHit32` (`64→32 B/px`), `rh_scratch_a/b` aliasing, `1440p`/`4K` auto-clamp, `RaysHouseVramReport`: `1080p -23.8%` (`-25.2%` w/ all modes), `1440p -55.8%`, `4K -80.3%` (`3,986.77 → 783.61 MiB`).
3. **W2-S3 (`soma_jepa_causal.rs` + Colab bench):** `MultiResHoloGrid16K` v2 (dual-logistic sharp-edge vis + `YCoCg` chromatic GI, exact `16,384 B`): `unclamped 0.05173` (`2.27×` vs PyTorch MLP `0.11757`, `4.40×` vs bare `0.22786`), `handbook 0.03954`, leaks `46→4`, chromatic `R-B 5.90×` ↓, Metal parity `max_err=0.000000`, `9.03 Mqueries/s` p50.
4. **W2-S4 (`check_rayshouse_wiring.py` + X17):** Added player/editor exposure & `1080p`/`4K` wall telemetry; live X17 RTX 3070 receipt refreshed (`PASS total_ms=719`, `136/136` + `152/152 wrong=0`, `tlas_update=1.00/0.00ms`).

## Verifier Gates (`passed: true`)
- `cargo test --release -p foreplay-render rays_house -- --nocapture` → **`117 passed; 0 failed; 1 ignored`** (`2.39s`).
- `fernbank_island --rt-ab-moonshots docs/amok/rays-house/assets/captures/w2_ab_fixed` → **`all_passed=true`**, `luma=0.1946`, `MAE=0.00407`, `RMSE=0.02982`.
