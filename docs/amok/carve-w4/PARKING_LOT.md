# `#1053` `carve_live` — Honest Parking Lot & Residual Risks

Every item below is explicitly **deferred** or **externally blocked** and is NOT claimed as shipped in Wave 3 or Wave 4.

| Item | Category | Current State | Unblock Requirement |
|---|---|---|---|
| **`x17` RTX 3070 1,000-Frame Capture** | Hardware Oracle | All current GPU timestamps (`24.999 → 8.838 → 4.124 → 1.778 ms`) were captured on Apple M5 Metal across 24 moving frames. Apple M5 Metal ≠ RTX 3070. | Run `carve_live` 1,000-frame `TIMESTAMP_QUERY` soak on `x17` RTX 3070 and record p50/p95/p99/max. |
| **Real `ski_stills.rs` `"carve"` PNG Reference Oracle** | Parity Gate | No committed `"carve"` reference PNG baseline from the CPU path tracer exists yet for `carve_live`'s 2nd CLI arg (`ref_path`). | Commit a headless `ski_stills` `"carve"` single-frame PNG oracle and wire automated `RMSE`/`PSNR` diff reporting. |
| **`RelightableFloraSplat48` `<15 m` Hybrid** | Visual Polish (Bet `#3`) | Outside `15 m`, 16-azimuth impostor quads remain crisp; extreme close-ups inside `15 m` do not yet transition to `TreeModel::bake_canopy_splats` (`porosity=0.48`, `translucency=0.30`). | Implement smooth `10..20 m` crossfade gated on `> +0.6 ms` / `> 2%` luma-pop kill criteria. |
| **`PixSomaV2GpuRunner` Live Pass** | Cross-PR Integration (`#1053 × #1054`) | Wave 3 provides the `Rgba16Float` HDR target and Wave 4 wires the live `Rgba32Uint` `PixSomaV2SurfaceCompact` MRT attachment (`SURFACE_FLAG_SSS_SNOW = 512`), but the full `PixSomaV2GpuRunner` (`var<workgroup> C_hid=16`) denoiser dispatch is not yet executed live on `hdr_tex`. | Bind `PixSomaV2GpuRunner` after Pass 2 and validate `< +0.8 ms` with zero moving-shadow ghosting. |
| **`tonemap=0.000ms` Metal Coalescing Note** | Telemetry Caveat | On Apple M5 Metal, `TIMESTAMP_QUERY` for Pass 3 (`carve_w3_tonemap`) reports `0.000 ms` due to hardware pass/command coalescing rather than literally zero execution time. | Treat `sum_p50` (`4.124 ms` / `1.778 ms`) as the authoritative total GPU frame cost; verify Pass 3 individually on `x17` Vulkan/DX12. |
| **`PR #20` — 9 Missing Files** | External Blocker | Blocked on 9 missing files waiting on Andreas. | Unblock once Andreas restores or supplies the 9 missing files on `PR #20`. |

## Capture Resolution Note

- Benchmark timings are measured at **`1920×1080`**.
- The committed visual review PNGs in `./assets/` (`carve_live_w2.png`, `carve_live_w2_f12.png`, `carve_live_w3.png`, `carve_live_w3_f12.png`) are **`1280×720`** RGBA8 captures. Both resolutions are explicitly labeled throughout this review.
