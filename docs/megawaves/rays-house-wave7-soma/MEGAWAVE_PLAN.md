# MEGAWAVE 7 PLAN — Kintsugi Energy/Caustics + 3 Untapped Soma-v2 Moonshots (`AMOK`)

> **Date:** `2026-12-26` · **Mode:** `ENGINE R&D` (`MPL-2.0`, `#![forbid(unsafe_code)]`, zero new `unsafe`)  
> **Baseline (Wave 6 Verified):** `1920×1080`, `367,883 / 367,883` tris (`100%`), `237,162` rays, `HDR MAE=0.03141`, `RMSE=0.08958`, `queue.submit()=2` (`1` runtime `!use_sr`), `125/125` tests, `18/18` wired.

## 1. `REALITY_ANCHOR` & Root Causes Found by Wave 7 `gaps-auditor`
1. **Double-counted ambient (`mean_luma +18.4%`, `0.1538 → 0.1821`):** `rh_m1` (`pipeline.rs:1709`) and `rh_m2_spatial` (`:2014`) already seed `u.ambient_gi.rgb`, yet `WGSL_SOMA_FUSED_PACK_EVAL_APPLY` (`:921-952`) adds `u.ambient_fill.rgb * hemi` a *second* time on both `.handbook`-hit and lit pixels.
2. **Broken caustic IOR (`caustic_hits = 0`):** `pipeline.rs:8804-8809` hardcodes `GpuPathTriangle.material_params[2] = 0.0` so `ior_base > 1.01` in `pathtracing_turbo.rs` never fires on water/glass triangles.
3. **Serialized `(1,1,1)` NRC training:** `haar_nrc.rs:357` & `pipeline.rs:6233` pack backprop into 1 workgroup (`14,872 B` shared mem).
4. **4K `128 MiB` wall (`16.18 B/px` max):** `RaysHouseSurface (64 B)`, `DenoiserPixelInput (48 B)`, `CausalSurfaceEvalAux (48 B)`, `DenoiserGuideAux (32 B)`, `TemporalMemory8Ch (32 B)` exceed `128 MiB` at native 4K.

## 2. Disjoint Parallel Slice DAG (`AMOK` Wave 7 — Zero Overlapping Files)
| Slice | Owned File(s) | Moonshot / Kintsugi Bet | Hard Kill Criterion |
|---|---|---|---|
| **`W7-S1`** | `rays_house/soma_had8_nrc.rs` (NEW) | **`1.00-Bit Pure Sign L2 Basis` + `AdaSign-Newton-Had8 ZO` (`tc15` + `M6_r003`)** — 12 atoms (`2,688 B`), 0-mul inner dot, `dispatch(8,1,1)`, `2,944 B` shared mem (`5.05×` smaller than `haar_nrc`) + `v4.2` error-feedback fold | Live Metal parity `<= 5e-4`; kill if `< 2.0×` faster train or `> 1.15×` RMSE |
| **`W7-S2`** | `rays_house/soma_looped_cfg_denoise.rs` (NEW) | **`Looped-Organ K=3` Denoiser + `CFG-Spectral` (`M9_r001` + `tc19`)** — 1 `128 B` block looped `K=3` in-WG (`0` extra G-buffer VRAM) + `(1+λ)*guided_k3 - λ*raw` (`λ∈[0,0.5]`) | Live Metal parity `<= 2e-3`; `K=3, λ=0.25` must beat `K=1, λ=0` PSNR by `>= +0.5 dB` |
| **`W7-S3`** | `rays_house/soma_procrustes_delta.rs` (NEW) | **`Pre-RoPE Procrustes` + Cayley Retraction (`proof_d`)** — **`44 B / 8 px = 5.5 B/px` = `43.51 MiB` @ 4K** (`-15.4%` vs `FWHT-64` `52 B`, `5.82×` vs raw `32 B`) | Kill if `centered_residual_std_ratio >= 0.85` or orthogonality drift `> 1e-2` after 64 steps |
| **`W7-S4`** | `rays_house/pipeline.rs` | **Kintsugi:** remove double-counted `ambient_fill * hemi` in `WGSL_SOMA_FUSED_PACK_EVAL_APPLY` + propagate real dielectric IOR (`1.33`/`1.5`) for `INSTANCE_FLAG_GLASS_OR_WATER` into `GpuPathTriangle.material_params[2]` | `mean_luma` parity tighter vs baseline (`0.1538`), lower `HDR MAE`, `caustic_hits > 0` if water/glass hits fire |

## 3. `NEXT_WAVE` (Wave 8)
- Native `4K` SoA split: reuse `PackedPrevSurface16` (`16 B/px`) + `PackedSurfaceShade16` (`16 B/px`), pack `DenoiserPixelInput`/`GuideAux` to `16 B/px`, and wire `ProcrustesDeltaTile44` (`5.5 B/px`) / `Fwht64TemporalTile` (`6.5 B/px`) live in `RayPipeline` frame graph.
