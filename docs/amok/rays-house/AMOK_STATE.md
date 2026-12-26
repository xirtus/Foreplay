# AMOK State — `rays-house` Wave 2 Complete (`117/117 PASS`, Real `1080p` Fernbank A/B Visual Proof)

- **Branch:** `super-persona-wip-2026-12-21` (`MPL-2.0`, `0` new `unsafe`, `0` warnings in `foreplay-render`)
- **Unified Apple M5 Metal Suite (`--release`):** **`117 passed; 0 failed; 1 ignored; 0 warnings`** (`2.39s`)
- **Bare-Metal SexOS RTX 3070 (`GA104-B`, `tether` `2026-12-24T17:28:38Z`):** **`PASS total_ms=719`** (down from `975 ms`), `136/136` + `152/152 wrong=0`, **`tlas_update = 1.00/0.00 ms`**

## Wave 2 Verified Wins
| Slice | Headline Outcome | Exact Metric |
|---|---|---|
| **W2-S1 + Blackout Fix** | Real `1920×1080` Fernbank Island A/B (`115,860` tris, `6` occluders) caught & killed P0 blackout (`pathtracing_turbo.rs:1700`) + `8×` Soma SRAM overhead (`soma_hologram_rt.rs:2535`) | `moonshot` `291.99ms / luma=0.0004` → **`152.64ms / luma=0.1946`** (`1.91×` faster, `MAE=0.00407`, `RMSE=0.02982`, `99.98%` skip) |
| **W2-S2** | `pipeline.rs` VRAM physics-floor cut + `PackedPrevSurface16` + `PackedBounceHit32` + `rh_scratch_a/b` aliasing + `1440p`/`4K` auto-clamp | `1080p`: `996.73 → 759.42 MiB` (`-23.8%`), `+All`: `1,194.48 → 893.89 MiB` (`-25.2%`), **`4K`: `3,986.77 → 783.61 MiB` (`-80.3%`)** |
| **W2-S3** | `MultiResHoloGrid16K` v2 (dual-logistic sharp-edge vis + `YCoCg` chromatic GI, exact `16,384 B`) | **`0.05173` unclamped (`2.27×` vs MLP `0.11757`, `4.40×` vs bare `0.22786`)**, **`0.03954` `.handbook`**, leaks `46 → 4`, chromatic `R-B` **`5.90×` ↓**, Metal parity **`max_err=0.000000`**, **`9.03 Mqueries/s`** |
| **W2-S4** | Honesty gate upgraded (`player_callers` + `1080p`/`4K` binding-wall telemetry) + live X17 RTX 3070 refresh | X17 `total_ms=719`, caught `CausalSurfaceEvalAux` `158.2 MiB` over `128 MiB` at `1080p` |

## Honest Open Wave 3 Items
1. **Replace (don't stack) baseline trace with Soma** so `moonshot` drops **below** `baseline p50=123.17ms` (currently `152.64ms`, `0.81×` because Soma runs *on top of* full baseline at `1080p`).
2. **Inspect the 3 black plunge-pool polygons** in `docs/amok/rays-house/assets/captures/w2_ab_fixed/moonshot_1080p.png` (caused by `soma_clamped=16,642` `.handbook` clamping the 3 submerged pool occluders).
3. **Fix `PLOC++` real-scene regression** (`SAH=18.401 vs 16.943`, `1.0860×` worse on 4,096 real Fernbank tris vs `0.8686` synthetic) and `CausalSurfaceEvalAux` `158.2 MiB` `1080p` binding wall.
4. **Stage `a1c609e89`** on X17 SexOS + run Colab T4 GPU latency check for `soma_jepa_rayshouse_colab_bench.ipynb`.
