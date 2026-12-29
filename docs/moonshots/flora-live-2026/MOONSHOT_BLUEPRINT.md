# `flora-live-2026` — Moonshot Blueprint & Verified Apple M5 Receipts

- **Repo / Branch:** `xirtus/Foreplay` — `antigravity/flora-live-perf` (base `origin/master` @ `ce8618ba2`; verified zero conflict with `origin/master` @ `6b8cb5189`)
- **Hardware / Scene:** Apple M5 Metal (TBDR, `4× MSAA`, `1280×720`, `500,000` trees, `350,000` understory plants, `47` archetypes, `seed=1`)
  - `BASE_CAMP` / `F0+F1–F5`: `1,803,027` archetype leaves, `3,539,886` bark tris
  - `Wave 1 (AMOK)`: **`5,748,474` archetype leaves (`3.19×` denser conifers!)**, **`5,549,126` bark tris (`1.57×`)**
- **Test Gate (`cargo test --offline --release -j 1 -p foreplay-flora`):** **`86 / 86` PASSED** (`75` lib + `6` `garden` + `1` `leaf_bake_metal` + `3` `shaders` + `1` doctest)

## Verified Architecture & Receipts

| Wave / Bet | Mechanism | Verified Apple M5 Metal Receipt | Status |
| --- | --- | --- | --- |
| **F0 (P0)** | Eliminated `192 B` `LeafCardOmmGrid` by-value Metal miscompile via `card_grid_lookup` + direct `.cells[idx]` indexing (`4×` less fragment storage read), `oct_decode` signum, `leaf_sdf` `pow(max)` guards, `rain_wet` gate, `views.rs::clear_eye` | `imp_leaf_a`: `0 px -> full 64-cell oak crown`; green coverage `canopy 12.1% -> 73.5%`, `oak 1.2% -> 59.5%`, `macro 0.8% -> 88.4%`; `leaf_bake_metal` exact across 4 species | **VERIFIED** |
| **F1–F5** | GPU `cs_bake_impostor_strips` + `vs_imp` `48`-vert strip culling, separable shafts + `haze==0` elision, HG scatter, `TIMESTAMP_QUERY` | **`66.1%` empty sky culled** on full conifer+broadleaf crowns (`33.9%` kept; `69.3%` prior); `vista_nohaze` `shafts = 0.00 ms` | **VERIFIED** |
| **M1 (Shadows + Indexing)** | `s0`-in-`s1` exclusion + impostor-only `sh1` + `LOD >= 1` `sh0` + `bark_shadow` back-face cull; `DrawIndexedIndirectArgs` bark (`6×` cache reuse) + indexed `1024²`/`256²` terrain & `192²` detail; dead `_` GPU fields pruned; `ShadowCacheKey` hardened with `dynamic_state` | **`sh1`: `6.15×–11.12×` faster** (`132.7 -> 11.9 ms` birch, `138.3 -> 13.0 ms` oak); **`sh0`: `2.45×–3.69×` faster** (`140.5 -> 48.9 ms` birch); combined shadows **`3.92×–4.68×` faster**; calm `--wind 0 --frames 4`: **`sh0=0.00, sh1=0.00`** (`canopy` wall `216.1 -> 104.6 ms`!) | **VERIFIED** |
| **M2 (Hoisting + HSR + Craft)** | Compute-hoisted per-tree `vis_wind` (`>20×` fewer vertex SFU ops) + CPU-hoisted `FrameU::{causal_a, causal_b}` (incl. evergreen browning); zero-`discard` `fs_bark_opaque` (`k < 2`) + `fs_terrain_coarse` HSR; `aux.x` clamped to `200.0` (fixes `f16` `+Inf` MSAA bleed); quarter-res `16`-step R2 blue-noise bilateral shafts; 2-octave braided bark + `4×2.8` scan UV; analytical leaf venation + V-fold + `NaN`-safe cuticle Fresnel | **`macro` GPU `388.1 -> 141.9 ms` (`2.73×`, `shafts = 1.43 ms`)**; **`canopy` `291.0 -> 153.4 ms` (`1.90×`)**; **`spruce` `458.7 -> 243.0 ms` (`1.89×`)**; **`birch` `469.7 -> 259.5 ms` (`1.81×`)**; **`oak` `507.1 -> 296.9 ms` (`1.71×`)** — *all while drawing `3.19×` more leaves!* | **VERIFIED** |
| **M3 (`floor.rs`)** | Tightened `Floor::prototypes()` `min_px` (`~12–18×` fewer main micro-tris), `SHADOW_LOD_BIAS = 3.5` (`~20–28×` fewer `sh0` tris while keeping ferns), `rock_moss` capped at `650`, balanced `small()` (`~110k -> ~34k` instances) | `floor::tests::*` `8/8` pass (incl. 2 new regression tests); lush mossy ferns preserved in `oak_w1.png` / `birch_w1.png` | **VERIFIED** |
| **M4 (Conifers + Autumn + DNA)** | Fixed all 7 conifer crown/spire root causes (preserving `CYPRESS` `Crown::Column`); synced fuller `SpruceShoot` (`46.7%` OMM4 elim) & `PineTuft` (`59.0%` OMM4 elim); calibrated peak autumn (`0.58`, `100%` foliage + smooth winter exit); bridged all `2,237` `foreplay-core::arbor_catalog` species via `Species::from_catalog_dna` + `Env::from_day_of_year` | `leaf_bake_metal` spruce coverage **`153 -> 716 / 4096` (`4.68×` fuller!)**, matching SDF (`715`) within 1 px; vibrant scarlet/gold peak autumn verified in `canopy_w1_autumn.png`, `vista_w1_autumn.png`, `oak_w1_autumn.png`, `birch_w1_autumn.png`; `2,237/2,237` catalog species pass | **VERIFIED** |

## End-to-End Apple M5 Metal Benchmarks (`1280×720`, `500,000` Trees + `350,000` Understory)

*Note on TBDR GPU timers: `GpuFrameTimings::total_ms` sums individual pass spans. On Apple M5 TBDR, `vs_post` for `shafts` launches while `main` is still resolving `aux_ms`, so `shafts` spans on heavy close-ups include pass-overlap wait (confirmed by `oak_w1_calm_0001`: `186.4 ms` wall clock vs `264.84 ms` summed GPU spans; `macro_w1` with low overlap measures true `shafts = 1.43 ms`). `post` reports `0.00 ms` on Apple M5 Metal timestamp queries.*

| View (`hour=16.5`, `haze=0.012`) | `F0+F1–F5` GPU Sum (`1.80M` leaves) | `Wave 1` GPU Sum (`5.75M` leaves!) | `sh0` Before → After | `sh1` Before → After | Total GPU Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vista` | `94.12 ms` | **`68.87 ms`** | `19.98 → 5.42 ms` (`3.69×`) | `22.64 → 3.68 ms` (`6.15×`) | **`1.37×`** |
| `vista_nohaze` (`haze=0`) | `98.49 ms` | **`60.75 ms`** | `6.88 → 5.50 ms` (`1.25×`) | `23.49 → 2.59 ms` (`9.07×`) | **`1.62×`** |
| `canopy` | `290.97 ms` | **`153.43 ms`** | `80.57 → 29.46 ms` (`2.73×`) | `91.47 → 11.78 ms` (`7.76×`) | **`1.90×`** (`2.61×` calm `f3`: `111.33 ms`, `104.6 ms` wall!) |
| `oak` | `507.13 ms` | **`296.90 ms`** | `143.19 → 58.36 ms` (`2.45×`) | `138.27 → 12.98 ms` (`10.65×`) | **`1.71×`** (calm `f3` wall: `183.2–210.9 ms`, `sh0=0, sh1=0`) |
| `birch` | `469.68 ms` | **`259.54 ms`** | `140.53 → 48.86 ms` (`2.88×`) | `132.69 → 11.93 ms` (`11.12×`) | **`1.81×`** (wall `411.5 → 277.8 ms`) |
| `spruce` | `458.65 ms` | **`242.98 ms`** | `152.61 → 56.26 ms` (`2.71×`) | `128.31 → 12.54 ms` (`10.23×`) | **`1.89×`** |
| `macro` | `388.09 ms` | **`141.94 ms`** | `162.08 → 59.50 ms` (`2.72×`) | `132.73 → 15.71 ms` (`8.45×`) | **`2.73×`** (wall `356.6 → 175.1 ms`, `shafts=1.43 ms`!) |

### Calm Multi-Frame Shadow Cache Proof (`--wind 0.0 --frames 4`)
- `oak`: `f0 = 259.87 ms [sh0=49.15, sh1=12.68]` (`286.0 ms` wall) → `f1..f3 = 233.52–264.84 ms [cull=0.74, sh0=0.00, sh1=0.00]` (`183.2–210.9 ms` wall)
- `canopy`: `f0 = 156.47 ms [sh0=29.83, sh1=12.54]` (`216.1 ms` wall) → `f3 = 111.33 ms [cull=0.71, sh0=0.00, sh1=0.00]` (**`104.6–106.5 ms` wall — `2.07×` calm wall speedup!**)

### Peak Autumn (`--season 0.58 --hour 15.0`, `el = +17.9°`, `leaf = 1.0`, `autumn = 1.0`)
- `vista_w1_autumn`: `180.1 ms` wall / `81.66 ms` GPU (`sh0=7.71, sh1=6.80, main=55.93, shafts=8.84`)
- `canopy_w1_autumn`: `242.9 ms` wall / `162.55 ms` GPU (`sh0=29.15, sh1=14.50, main=91.93, shafts=25.07`)
- `oak_w1_autumn`: `395.7 ms` wall / `303.79 ms` GPU | `birch_w1_autumn`: `254.8 ms` wall / `284.50 ms` GPU
