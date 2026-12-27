# Parking Lot & Falsification Graveyard — `crowd-1056-moonshots`

Every bet in this `/amok` wave was falsified on real Apple M5 Metal (`1280×720`, `--release`, `N = 10,000` finished `GENNY` people) or via isolated `rustc -O` probe (`M-OUT-5`). Winners shipped **ON by default**; losers were **removed completely** from runtime code & VRAM.

## Live Apple M5 Metal Ablation Results (Measured 2026-12-27, `/tmp/amok-1056-all/metrics.json`)

| Config | Overview ms | Street ms | Closeup ms | ΔStreet ms | ΔClose ms | HairCulled | Close PSNR | Close SSIM | PanRMS (±0.2°) | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `R3+M8` (base) | 2.38 | 4.96 | 5.00 | +0.00 | +0.00 | — | 99.99 | 1.0000 | 0.12629 | **KEEP (`M8` ON)** |
| `+M-OUT-1` `backface_skin` | 2.30 | 4.81 | 4.72 | **-0.14** | **-0.28** | — | 48.29 dB | 0.9996 | 0.12631 | **KEEP (`M-OUT-1` ON)** |
| `+M-OUT-2` `hair_cull` | 2.40 | 4.80 | 5.03 | -0.16 | +0.03 | **16 / 6,952 (0.2%)** | 75.32 dB | 1.0000 | 0.12629 | **GRAVEYARD (NO-GO)** |
| `+M-OUT-3` `pose_cache_64` | 2.25 | 5.24 | 4.82 | **+0.29** | -0.18 | — | 33.34 dB | 0.9907 | 0.12625 | **GRAVEYARD (MIXED)** |
| `+M-OUT-4` `hair_aa` | 2.13 | 5.19 | 5.25 | **+0.23** | **+0.25** | — | 45.67 dB | 0.9997 | 0.12616 | **GRAVEYARD (NO-GO)** |
| `+M-OUT-6` `2zone_cloth` | 2.24 | 4.91 | 5.10 | -0.05 | +0.10 | — | 26.54 dB | 0.9763 | 0.13148 | **GRAVEYARD (VISUAL)** |
| `ALL` (`M8+1+2+3+4+6`) | 2.35 | 4.56 | 4.63 | -0.40 | -0.37 | 16 / 6,952 (0.2%) | 25.63 dB | 0.9670 | 0.13138 | *(reference only — dominated by `M8+M-OUT-1` without dead VRAM/visual bleed)* |

## Killed Bets & Why

### `M-OUT-2` — GPU `64`-tri inner-skull-sphere occlusion culling on `HeroLod0` hair
- **Kill reason:** Even after azimuth+height spatial sorting around the back/side cranium (`y >= 0.895 * h, z <= cz`, conservative `0.85×` radius margin = `0.055–0.063 m`), only **16 / 6,952 clusters (`0.2%`)** fell completely inside the inscribed skull occlusion cone. Meanwhile it cost **`29.89 MiB` of `hero_hair_ibo_buf` VRAM** (`164%` of all 3D meshes combined!) and **`+0.03 ms`** on `closeup`.
- **Revisit trigger:** Real per-archetype convex-hull/depth-pyramid Hi-Z visibility buffer (`visbuf`) occlusion, or hair-card LOD simplification in `foreplay-persona`.

### `M-OUT-3` — `64`-frame quantized single-tap pose cache (`PoseAtlas` `667 → 3,331 KiB`)
- **Kill reason:** Saved `-0.18 ms` on `closeup` and `-0.13 ms` on `overview`, **but regressed `street` by `+0.29 ms`** (`4.96 → 5.24 ms`) due to L1/L2 cache thrashing across `3,331 KiB` (`+2,664 KiB` / `+2.60 MiB` vs `667 KiB`) when 20 heroes + 128 near + 316 crowd sample concurrently, AND dropped static `ClosePSNR` to `33.34 dB` (`SSIM 0.9907`).
- **Revisit trigger:** Dual-quaternion or delta-compressed `32`-frame pose cache that stays inside Apple M5 L2/SLC cache.

### `M-OUT-4` — Distance-gated anisotropic hair AA/shimmer damper (`fwidth(n)` @ `10..42 m`)
- **Kill reason:** Only reduced `±0.2°` micro-pan RMS luma diff from `0.12629 → 0.12616` (`-0.10%` — imperceptible), while costing **`+0.23 ms` (`street`) / `+0.25 ms` (`closeup`)** from per-pixel `fwidth(n)` + `normalize`.
- **Revisit trigger:** Integrate with temporal anti-aliasing (TAA) or bake roughness mip variance into `ImpostorLod3` / hair cards once model work opens.

### `M-OUT-6` — Rest-height `y < 0.56 * h` 2-zone cloth tint bit in `color_mat.a`
- **Kill reason (visual inspection caught it!):** Cutting at a flat height plane bleeds across the bottom hem and cuffs of shirts (`crowd_10k_closeup_2zone.png`, `crowd_10k_street_2zone.png`) and splits dresses into awkward two-tone gradients.
- **Right fix (future `S2` ticket):** Tag `garment_zone` (`Top = 0`, `Bottom = 1`) from the **actual Savile garment slot ID** in `foreplay-persona/src/crowd_archetype.rs` — zero shader bleed, zero extra vertex bytes!

### `M-OUT-5` — `Iguazu::Grist` verbatim `M4` `64→32B` port
- **Kill reason (scout probe `/Users/xmacbookm5/.gemini/antigravity/brain/c88af3e5-0977-4730-b2e7-f2ced76c1e40/scratch/m_out_5_probe.rs`, `rustc -O`, external scratch dir):** `Iguazu::Grist` `Grain` is **already `32 B`** (`GRIST_STRIDE=32`), so a verbatim `64→32 B` `M4` port is a no-op (`NO-GO`).
- **Adapted `GO` (separate follow-up PR outside `#1056`):** Fuse `GRIST_CRYSTAL_PACK_WGSL` in-place to kill the `32 B` `out_grains` mirror (**`-50%` live VRAM**: `-3.05 MiB` @ 100k, `-30.52 MiB` @ 1M; optional `24 B` static crystal = **`-62.5%`**), and adopt `M8`'s 1-wg exclusive prefix-sum to unify `K` multi-material piles and make `Grist::deal` deterministic (`0.0153 ms` p50 @ `6,250` chunks).

## Clean Shipped Final Run (`/tmp/amok-1056-final/metrics.json`, `M8 + M-OUT-1` ON, post-GAP_LEDGER fixes)
- `Sweep N=10,000`: **`3.88 ms` GPU** (`4.24 ms` tot = **`235.6 FPS`**, `2.09×` vs R1 `8.11 ms`)
- `Overview`: **`2.56 ms`** (**`390.6 FPS`**) | `Street`: **`4.05 ms`** (**`246.9 FPS`**) | `Close-Up`: **`4.27 ms`** (**`234.2 FPS`**)
- `PGA GPU 10k`: **`0.316 ms`** | `ImpostorAtlas bake (K=4)`: **`51.68 ms`**
- `Draw calls`: **`26` total indirect crowd draws** (`24` 3D = `12` solid all-`Skin` + `12` double-sided `Ribbon`, plus `1` impostor + `1` ground shadow)
- `InstanceBufs`: **`1.68 MiB`** (`0.92 MiB` `instances_3d` + `0.31 MiB` `pending_3d` + `0.46 MiB` `impostor`; `M8` pair = **`1.22 MiB`**, `-77.8%` @ `K=4` / `-98.9%` @ `K=82` vs `O(K×N)`)
- `PoseAtlas`: **`667.0 KiB`** (`683,008 B`) | `3D Meshes`: **`18.20 MiB`** (`19,086,272 B`)

## Biggest Upstream Discovery Parked for Model/LOD Wave (Claude Dec 31+)

- **`EyeOrDetail` (`mat=3`) = `29,058–30,816` triangles per `HeroLod0` character** (`25–30%` of the entire mesh — `10×` more triangles than Tunde's hair!):
  - `Selene`: `skin=35,386 hair=35,706 cloth=14,215 eye=29,058` (`114,365` total)
  - `Leander`: `skin=24,862 hair=8,206 cloth=34,430 eye=29,722` (`97,220` total)
  - `Imani`: `skin=28,444 hair=81,606 cloth=31,457 eye=29,186` (`170,693` total)
  - `Tunde`: `skin=30,074 hair=2,500 cloth=38,848 eye=30,816` (`102,238` total)
  - **Why we did NOT backface-cull `mat=3` here:** eyelashes/brows share `EyeOrDetail` as open double-sided ribbons, so backface-culling `mat=3` would drop lashes. Separating closed eyeballs from open lashes or decimating `EyeOrDetail` `30k → 3k` in `foreplay-persona` is the single largest remaining win (**`-25%` `HeroLod0` triangles**) once model/asset work opens.

## Pre-Existing Unrelated CI Shards Observed on `#1138`
- Shard 2 (`foreplay-rays-gate` — 7 GPU tests fail on headless CI)
- Shard 7 (`foreplay-harness` — exit code 101)
- Shard 10 (`foreplay-player` — SIGSEGV after ALSA error)
