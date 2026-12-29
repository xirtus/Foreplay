# `#1053` `carve_live` — 150% Beyond Gaps (12 Ranked Moonshots)

Source portfolio: [CYNIC_AND_MOONSHOTS.md](../../moonshots/carve-w3/CYNIC_AND_MOONSHOTS.md).  
Four high-leverage bets are **selected and built in Wave 4** (stacked on `#1161`): **`#9`**, **`#2`**, **`#1`**, and **`#5`**.

---

## 1. Wave 4 Selected Bets (Built / Stacked on `#1161`)

| # | Moonshot Bet | Mechanism | Falsification Probe | Kill Criterion | Status |
|---|---|---|---|---|---|
| **#9** | **GPU-Driven `ImpostorOutlineLut` Strip-Trimmed Indirect Quads** | Bind `outline_spruce`/`outline_fir` (`36,864 B` each, `73,728 B` total, baked in W3) directly in the vertex shader to emit tight **8-strip triangle ribbons** per azimuth instead of full rectangles — eliminating empty-sky pixel overdraw on `1,013` trees | Overdraw fragment counter before/after on `1,013` trees | `< 20%` fillrate cut | **W4 Built** |
| **#2** | **Texel-Snapped Dual-Cascade Conifer Shadow Field + Soft Crown Transmittance** | Texel-snap sun ortho origin to eliminate camera-motion shimmer; upgrade toward `Rg16Float` variance/optical-depth shadow map `(min_depth, optical_thickness)` for dappled needle transmittance | Shadow variance across 24 moving frames | `> +0.3 ms` or temporal shimmer `> 1%` | **W4 Built** (texel-snapped sun ortho) |
| **#1** | **Analytical Micro-Corduroy Specular Antialiasing (LEADR/LEAN Snow)** | Store directional slope variance `(var_x, var_z, cov_xz)` alongside `(h, dh_dx, dh_dz)` in the `512²` mip chain so distant corduroy transitions cleanly into physically exact anisotropic GGX sheen | `1280×720` grazing sweep RMSE vs `4×4` supersampled ground truth | `< 15%` RMSE improvement or `> +0.15 ms` | **W4 Built** |
| **#5** | **1-Pass `PixSoma-Cine v2` Live Fused Denoiser (`#1053 × #1054`)** | Emit live `Rgba32Uint` `PixSomaV2SurfaceCompact` (`16 B/px`, `SURFACE_FLAG_SSS_SNOW = 512`) MRT attachment from Pass 2 so `PixSomaV2GpuRunner` (`var<workgroup> C_hid=16`) binds directly onto `hdr_tex` | Measure `gpu_ms` + `RMSE` vs `ski_stills.rs` | `> +0.8 ms` or temporal ghosting on moving shadows | **W4 Built** (live MRT attachment; runner pass in Parking Lot) |

---

## 2. Full 12-Bet Moonshot Matrix (`CYNIC_AND_MOONSHOTS.md`)

| # | Bet Title | Core Idea | Probe | Kill Criterion | Status |
|---|---|---|---|---|---|
| 1 | LEADR/LEAN Micro-Corduroy AA | Slope variance `(var_x, var_z, cov_xz)` in `512²` mip chain | Grazing sweep RMSE vs `4×4` SS | `< 15%` RMSE gain or `> +0.15 ms` | **W4 Built** |
| 2 | Texel-Snapped Sun Ortho / Dual-Cascade Shadow | Snap ortho origin + optional `Rg16Float` optical depth | 24-frame shadow variance | `> +0.3 ms` or shimmer `> 1%` | **W4 Built** |
| 3 | Impostor-to-`RelightableFloraSplat48` Hybrid (`<15 m`) | Seamlessly switch to `bake_canopy_splats` (`porosity=0.48`, `translucency=0.30`) inside `15 m` | `f0..f24` transition sweep at `10..20 m` | `> +0.6 ms` or `> 2%` luma pop | Deferred (Parking Lot) |
| 4 | Hillaire Sky-View + Snow-Bounce LUT (`64×32`) | Rayleigh/Mie sky dome + ~90% snow-albedo bounce at `2,500 m` | Shadow-side hue delta vs `ski_stills.rs` | `< 10%` color delta cut | Backlog |
| 5 | Live `PixSoma-Cine v2` MRT + Denoiser Hook | `Rgba32Uint` `PixSomaV2SurfaceCompact` MRT + `PixSomaV2GpuRunner` | `gpu_ms` + `RMSE` vs `ski_stills.rs` | `> +0.8 ms` or shadow ghosting | **W4 Built** (MRT) / Runner deferred |
| 6 | Standalone `carve-bench` Harness | Split `carve_live` from 60-dep `foreplay-showcase` (`61 min → ~90 s` cold) | Clean-target cold build wall-clock | `< 5×` speedup | Backlog |
| 7 | Half-Res Bilateral Bent-Normal Snow AO | `960×540` horizon occlusion + snow bounce with depth-aware upsample | Mogul trough contrast vs path tracer | Haloing or `> +0.35 ms` | Backlog |
| 8 | Near-Field `SNOW_WGSL` POM (`<6 m`) | 6-step parallax occlusion mapping using real `SNOW_WGSL` micro-grains | Visual A/B at `2 m` + GPU ms | `> +0.5 ms` or swimming | Backlog |
| 9 | 8-Strip `ImpostorOutlineLut` Indirect Quads | Vertex-shader 8-strip triangle ribbons from `73,728 B` LUT | Overdraw fragment counter on `1,013` trees | `< 20%` fillrate cut | **W4 Built** |
| 10 | Temporal Sparkle Reprojection (Crystal IDs) | Anchor `snow_glint` to stable world-space 3D crystal cells + cone | 24-frame moving sparkle variance | Luma spikes `> 0.5%` | Backlog |
| 11 | Zero-Readback GPU `Powder` Oracle Diff Pass | Compute `(luma_delta, rmse, psnr)` in `16 B` on GPU vs `8.3 MB` readback | Match CPU `compare_rgba` to `<1e-5` | `> 0.1 ms` | Backlog |
| 12 | Ski-Track Carve History Ring (`512²`) | World-scrolling `Rg16Float` displacement/compaction ring tied to `#952` | 1,000-frame scrolling soak | `> +0.25 ms` or seam `> 0.5 mm` | Backlog |

---

## 3. Competitive Context

Generic general-purpose engine pipelines incur heavy G-buffer, virtual-shadow, and temporal-accumulation overhead that erodes crisp 1-inch alpine corduroy at 60–120 fps on mid-range GPUs. Combining analytic height derivatives, real `matsynth::snow::SNOW_WGSL`, tight `ImpostorOutlineLut` ribbons, and `SURFACE_FLAG_SSS_SNOW = 512` delivers deterministic, editable snow physics **`4.0×`–`9.4×` under the `16.67 ms` 60 fps budget** on Apple M5 Metal.
