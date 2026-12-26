# Rays House `BASELINE.md` (`--release` Observed Numbers — Post-Wave 5)

All numbers below are **real observed measurements** on **Apple M5 (Metal, IntegratedGpu, `wgpu 30.0.2`)**. Unmeasured OS columns are explicitly marked `Projected`.

## Verified `--release` Gate 2 Micro-Benchmarks (`black_box`)
| Subsystem | Metric | Observed (`--release`, Apple M5) | Verdict |
|---|---|---|---|
| `light_tree` (`node_importance_brdf_cone`) | `50,000` evals | **`90.57 Mnodes/s`** (`min/p50/p99 = 10.42 / 10.50 / 23.58 µs`) | CRYSTALLIZED |
| `light_tree` (`export_gpu_entries`, 512 entries) | GPU export latency | **`0.50 / 0.54 / 1.33 µs`** | CRYSTALLIZED |
| `sasos_world_slab` (`DemandPagedRayFaultRing`) | 100 frames, dedup + Clock eviction | **`min=4.42 / p50=6.21 / p99=46.83 µs/frame`** (`11,200` coalesced, `0` dropped; **42× below `2,000 µs` budget**) | CRYSTALLIZED |
| `soma_hologram_rt` (`N=640`, exact `16 KiB`) | `f32` (`4,096` slots) | `13.54 Mqueries/s` · `rmse=0.56060` · `p50=73.71 µs` | BASELINE |
| `soma_hologram_rt` (`N=640`, exact `16 KiB`) | `packed_f16` (`8,192` slots) | **`14.47 Mqueries/s`** · **`rmse=0.24035` (`2.33×` lower error)** · **`p50=42.46 µs` (`1.74×` faster)** | CRYSTALLIZED |
| `gpu_hploc` (`build_ploc_bvh2_cpu` vs Turbo SAH) | BVH quality ratio | **`PLOC++ SAH=13.6872` vs `15.7585` (`ratio=0.8686`, `13.1%` better)** | CRYSTALLIZED |
| `handle_table` (`PersistentBindTable`, 128 handles) | 1,000-frame steady state | **`min=83 / p50=250 / p99=458 ns/frame`**, **`0` rebuilds** after frame 0 | CRYSTALLIZED |
| `sms_caustics` (`WGSL_SMS_CAUSTICS_COMPUTE`) | Naga + live Metal | `6` storage bufs, `2 KiB` `var<workgroup>`, focused caustic PASS | CRYSTALLIZED |
| SexOS RTX 3070 `nvk_sexos_speed_check` (60 rounds) | Physics floor (`tether`) | **`410.6 GB/s` VRAM (`91.8%` peak)** · **`11.58 TFLOP/s` FP32 (`95%` Ampere peak)** | **MEASURED** |

## Verified Suite & End-to-End Gates
- `foreplay-render` `--release` Metal suite (`task-834` + `task-843`): **`133 passed; 0 failed; 1 ignored; 0 warnings`**.
- `fernbank_island --rt-verify` (`task-598`, dev profile, `WgpuRayQuery`): **`all_passed=true | M1=true M2=true M3=true`** (`192×128` & `1920×1080`, `RefPT PSNR=37.90 dB`, `M1a Sun ratio=12785.9×`).
- `LightTree` occlusion-guided tracker: wasted occluded rays `50.6% → 18.5%` (`2.73×` reduction, `rel_err=0.249%`).
- `GaussianRelief` 24-lobe fitter: sharp crease `4.064 → 2.791 mm` (`max 10.940 → 5.459 mm`), smooth coupon `0.859 → 0.660 mm`.
- `ForeplayDenoiser` multi-biome `.fprd` (6 biomes on Metal): `mean_base_rmse=0.16927 → mean_trained_rmse=0.14583` (`4/6` biomes improved).

## Multi-OS Status
| OS / Backend | Status | Notes |
|---|---|---|
| macOS (Apple M5 Metal / `WgpuRayQuery`) | **Measured** | `--release` verified (`134/134`, `0` warnings; `1080p` `0.37 ms` Station 3) |
| SexOS Bare-Metal (`RTX 3070 Laptop`, `NVK NV174` Mesa 25.0.3, Vulkan `1.4.363`) | **Measured** (via `tether`) | **`[rayshouse.rq] PASS total_ms=702`** · `step=1 hits=136/136 wrong=0 (build=89.00ms, trace=1.00ms)` · `step=2 tlas_update hits=152/152 wrong=0 (build=1.00ms, trace=0.00ms)` · `device=116ms`, `pipeline=611ms` |
| Windows (D3D12) | Projected | Awaits Windows hardware run |
| Linux (Vulkan) | Projected | Awaits Linux hardware run |
