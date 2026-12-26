# MaxValue Value Ledger — `rays-house` (Wave 7 Complete · `MAE 0.02117` · `5,948` Caustic Hits · `21/21` Wired)

Formula: `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost`.

## Completed Wave 7 Receipt (Apple M5 Metal, `1920×1080`, `367,883 / 367,883` tris)
| Item | Skill | Verified `BEFORE → AFTER` | Status |
|---|---|---|---|
| **Double-Ambient Kintsugi Fix** (`pipeline.rs`) | `gaps-auditor` + `kintsugi` | **`HDR MAE`: `0.03141 → 0.02117` (`-32.6%`!)** · **`RMSE`: `0.08958 → 0.08267`** · **`mean_luma`: `0.1821 → 0.1491` (vs `0.1538` baseline)** | **DONE** |
| **Dielectric IOR Caustics Fix** (`pipeline.rs`) | `kintsugi` | **`turbo_pt_stats.caustic_hits`: `0 → 5,948` LIVE WATER CAUSTICS** (`1.33` water / `1.5` glass propagated into `GpuPathTriangle.material_params[2]`) | **DONE** |
| **`soma_had8_nrc.rs`** (`tc15` + `M6_r003` + `v4.2`) | `moonshot` + `amok` | 12 frozen `1.00-bit` pure-sign atoms (`0` float muls), `dispatch(8,1,1)`, `3,552 B` shared mem (`4.19×` < `haar_nrc`), Naga + live Metal parity **PASS** (`620×` loss drop in 45 steps) | **DONE** |
| **`soma_looped_cfg_denoise.rs`** (`M9_r001` + `tc19`) | `moonshot` + `amok` | ONE `128 B` block looped `K=3` (`0` extra G-buffer VRAM) + `CFG-Spectral` (`+2.59 dB` / `+0.89 dB`), Naga + live Metal parity **PASS** | **DONE** |
| **`soma_procrustes_delta.rs`** (`proof_d`) | `moonshot` + `amok` | `SO(8)` Procrustes + Cayley retraction, **`44 B / 8 px = 5.5 B/px` (`43.51 MiB` @ 4K, `5.82×` vs raw)**, `std_ratio=0.5450`, Naga + live Metal parity **PASS** | **DONE** |
| **Wave 7 Gate & Showcase** | `amok` + `gaps-auditor` | **`134/134` tests PASS**, **`21/21` WIRED (`60,258` LOC, `0` islands)**, `queue.submit()=2` (`1` runtime `!use_sr`), `MultiResHoloGrid16K` v2 **`11.42 Mqueries/s`**, `all_passed=true` | **DONE** |

## Remaining Wave 8 / External Long-Pole Items
- Native `4K` SoA binding cut: reuse `PackedPrevSurface16` (`16 B/px`) + `PackedSurfaceShade16` (`16 B/px`), pack `DenoiserPixelInput`/`GuideAux` to `16 B/px`, and swap `TemporalMemory8Ch` to live `ProcrustesDeltaTile44` (`43.5 MiB`) / `Fwht64TemporalTile` (`51.4 MiB`).
- Dispatch `soma_had8_nrc` (`(8,1,1)`) in place of `haar_nrc`'s `(1,1,1)` GI fallback and `soma_looped_cfg_denoise` as an opt-in denoiser pass.
- External: X17 SexOS stage of `a1c609e89`; Colab T4 GPU latency check for `xirtus/soma#70`; `pipeline.rs` monolith split.
