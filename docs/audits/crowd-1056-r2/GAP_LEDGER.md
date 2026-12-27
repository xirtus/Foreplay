# Gaps Audit Ledger — `crowd-1056-r2` (`gsplat` Cross-Pollination) — FINAL

**Scope:** `crates/foreplay-persona/src/{crowd_lod.rs,crowd_archetype.rs}`, `crates/foreplay-render/src/{crowd_impostor.rs,crowd_renderer.rs,persona_crowd_anim_gpu.rs}` (`0` edits to `foreplay-motion`, `#1045`, or `play/render.rs`, `#1055`, or `Cargo.toml`).  
**Baseline HEAD:** `origin/master` @ `29ca769db` (Apple M5 Metal, `1280×720`, `--release`, private `CARGO_TARGET_DIR=/tmp/crowd-1056-gsplat`).  
**Result:** **0 open P0 · 0 open P1** on touched scope.

## Measured `BEFORE → AFTER` Delta (Apple M5 Metal, `1280×720`, `--release`)

| Metric | Baseline (`29ca769db`) | After (`K1+M1+M2b+M3`) | Delta |
|---|---:|---:|---|
| `[10k Overview]` (`9,372` impostors, `0` 3D) | `8.50 ms` | **`2.46 ms`** | **`3.46×` faster (`406.5 FPS`)** |
| `[Sweep N=10k]` (`15/121/392/2575`) | `8.11 ms` (`8.62 ms` total) | **`5.45 ms`** (**`5.99 ms` total**) | **`1.49×` faster (`167.0 FPS`)** |
| `[10k Street]` (`20/128/316/2298`) | `5.97 ms` | **`5.71 ms`** | **`1.05×` faster (`175.1 FPS`)** |
| `[10k Close-Up]` (`25/144/429/1623`) | `6.12 ms` | **`6.08 ms`** | **`164.5 FPS`** (now `87%` 3D skinned) |
| `InstanceBufs` (`80 B → 48 B` `fp16`) | `10.40 MiB` | **`5.95 MiB`** | **`-42.8%` VRAM & GPU instance BW** |
| `ImpostorAtlas` bake (`K=4`) | `692.6 ms` | **`160.7 ms`** | **`4.31×` faster** |
| `ImpostorAtlas` bake (`K=1`, `Selene`) | `299.37 ms` | **`24.50 ms`** (`19.88 ms` best) | **`12.22×` faster** |
| `az=0/45/135/240°` fg delta @ `55 m` | `0.171 / 0.043 / 0.124 / 0.735%` | **`0.201 / 0.316 / 0.403 / 0.382%`** | **ALL `< 1.0%` PASS** |
| `az=0/45/135/240°` full delta @ `55 m` | `0.946 / 0.580 / 0.326 / 0.674%` | **`0.977 / 0.223 / 0.639 / 0.321%`** | **ALL `< 1.0%` PASS** |
| `[Parity N=64]` | `0.165%`, `30.26 dB`, `SSIM 0.9840` | `0.167%`, `30.22 dB`, `SSIM 0.9840` | PASS |
| `[Parity N=256]` (`108` impostors) | `0.199%`, `fg_core 2.886%`, `SSIM 0.9768` | `0.199%`, **`fg_core 2.842%`**, `SSIM 0.9768` | PASS (`fg_core` improved) |
| `[Walk-In 24]` max adj lum jump | `2.01%` | **`2.00%`** | PASS (improved) |
| `cull_compute_ms` (`TIMESTAMP_QUERY`) | Unmeasured | **`0.020–0.021 ms`** (`20–21 µs`) | **BLIND_SPOT CLOSED** |

### Pass-Isolation Profile (`1280×720`, 10,000 people, Apple M5 Metal)
- `overview`: `full=2.47 ms | cull=0.020 ms | sky=0.59 ms +shadow=0.22 ms +3d=0.07 ms +imp=1.77 ms`
- `street`:   `full=5.61 ms | cull=0.020 ms | sky=0.57 ms +shadow=0.08 ms +3d=4.76 ms +imp=0.64 ms`
- `closeup`:  `full=5.89 ms | cull=0.021 ms | sky=0.62 ms +shadow=0.00 ms +3d=5.13 ms +imp=0.52 ms`

*(Note: `M2` pure single-shade was falsified by `az=0° full_delta=1.023%` and replaced by `M2b` exact per-material pre-blended G-buffer shading — `0.201%` fg / `0.977%` full PASS with 0 extra texture fetches.)*

## Gap Closure Status

| ID | Class | Severity | Status | Evidence |
|---|---|---|---|---|
| **`G-R2-1`** | `PERF_FLOOR` | **P1** | **CLOSED** | `M1` AccuTile tight quad + `M2b` per-material pre-blended G-buffer (`overview` `8.50 → 2.46 ms`, `3.46×` faster; all 4 azimuths `< 1.0%`). |
| **`G-R2-2`** | `PERF_FLOOR` (`BLIND_SPOT`) | **P1** | **CLOSED** | `CrowdPassMask` + `TIMESTAMP_QUERY` pass-isolation profiler added to `CrowdRenderer` & `ten_thousand_people_gate` (`cull=0.020 ms`, real wall-clock render-pass splits). |
| **`G-R2-3`** | `REALITY` | **P1** | **CLOSED** | `K1`: fixed `4×4`/`2048×2048` doc drift, batched `bake()` (`K×4 → K` submits, `4.31×`–`12.22×` faster), encoder-timeline `indirect_*_reset_buf` + `clear_buffer(&stats_buf)`, `b_stats` overflow guard, deleted unused `indirect_3d_reset_template`. |
| **`G-R2-4`** | `PERF_FLOOR` | **P1** | **CLOSED** | `M3`: `CrowdSkinnedInstanceGpu` & `CrowdImpostorInstanceGpu` packed to `48 B` `fp16` (`-42.8%` `InstanceBufs`, `10.40 → 5.95 MiB`), dead `instance_seed` removed. |
| **`G-R2-5`** | `REALITY` | P2 | DOCUMENTED | Nearest `mat_kind` vs linear `alb`/`normal` seam edge fringe noted; `< 1%` verified at `55 m`. |
| **`G-R2-6`** | `REALITY` | P2 | DOCUMENTED | Non-uniform inverse-transpose normal scaling on `vs_impostor` deferred (minor delta vs `vs_skinned_3d`). |
| **`G-R2-7`** | `PARITY` | P2 | **NEXT_WAVE** | Pass isolation now proves **`85%–87%`** of `street`/`closeup` (`4.76–5.13 ms`) is `skinned_3d` (`4×2 = 8` matrix reads/vert). Top next target: per-instance bone-palette pre-blend compute pass. |
| **`G-R2-8`** | `MAX_POTENTIAL` | P2 | **NEXT_WAVE** | Prefix-sum `O(N)` 3D instance buffer + `K=8..16` cached `Attire::to_bytes` + 2-zone cloth tint (`cloth_tint_pad.w`). |
