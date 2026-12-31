# AMOK State — `crowd-1056-moonshots` (FINAL)

**Branch:** `gemini/crowd-1056-amok-all` (stacked cleanly atop `gemini/crowd-1056-r3-skinned` @ `81ab9daf5`, PR `#1138`)  
**Status:** All 7 bets falsified on real Apple M5 Metal (`1280×720`, `--release`) / `rustc -O` probe (`M-OUT-5`). **2 verified winners shipped ON by default (`M8` + `M-OUT-1`)**; **4 losers removed cleanly** (`-32.49 MiB` dead VRAM reclaimed).

## Shipped Architecture (`M8 + M-OUT-1`)

- **`M8` (`O(N)` 3-Stage Prefix-Sum Compaction, `K <= 85`, `N <= 2,000,000`):**
  - `cs_cull_and_count → cs_prefix_sum_buckets → cs_scatter_3d`
  - `instances_3d_buf` (`2N × 48 B` = `0.92 MiB`) + `pending_3d_buf` (`2N × 16 B` = `0.31 MiB`) = **`1.22 MiB` total** (`-77.8%` vs `5.50 MiB` @ `K=4`, **`-98.9%` vs `112 MiB` @ `K=82`**).
  - Explicit `MAX_CROWD_ARCHETYPES = 85` and `MAX_CROWD_PEOPLE_CAPACITY = 2,000,000` guards.
- **`M-OUT-1` (Hardware Backface Culling on Closed All-`Skin` Triangles):**
  - Partitioned IBO & `2 * B` `indirect_3d_buf`: `[0..B]` solid all-`Skin` (`cull_mode: Back`) | `[B..2B]` double-sided `Cloth + Eye + Hair + mixed` (`cull_mode: None`).
  - Submits **`26` honest indirect crowd draws** at `K=4` (`24` 3D + `1` impostor + `1` ground shadow).
  - Verified **`0` visual holes** (`PSNR 48.29 dB`, `SSIM 0.9996`).
- **Graveyarded bets:** `M-OUT-2`, `M-OUT-3`, `M-OUT-4`, `M-OUT-6` (plus verbatim `M-OUT-5` `NO-GO`, adapted `GO` documented in `PARKING_LOT.md`).
