# Megawave Plan — `rays-house-wave3` (1-Year Horizon Compression & Next Compounding Leaps)

> **Mode:** ENGINE R&D (`/maxvalue /megawave /amok`, **strictly serial `-j 4` when machine load > 0**)  
> **Branch:** `super-persona-wip-2026-12-21` (`MPL-2.0`, `0` new `unsafe`, `0` islands)

---

## Stage 1: `REALITY_ANCHOR` (Measured 2026-12-25)
- **Live `1920×1080` Fernbank Showcase (`367,883` tris, Apple M5 Metal):**
  - Baseline `p50 = 103.48 ms` (`p95 = 108.14 ms`)
  - **Moonshot `p50 = 48.51 ms` (`p95 = 49.62 ms`) → `2.13×` faster!** (`ray_skip = 93.84%`, `MAE = 0.03677`)
- **BVH2 Quality (`gpu_hploc.rs`):** `PLOC++` beats Turbo on **ALL 4** fixtures including real Fernbank (`0.9864×`, `delta = -0.18`; Mixed-4096 `0.8033×`; Shell-4096 `0.9528×`; Uniform-256 `0.8669×`).
- **VRAM Wall (`check_rayshouse_wiring.py --strict`):** **PASS** (`0` islands, `0` counter-only toggles, **`5/5` player-exposed**, **`1080p OVER: -`**; `CausalSurfaceEvalAux` `80 → 48 B`, `1080p` VRAM `1,194.48 → 798.98 MiB`).
- **16 KiB Representation (`xirtus/soma#70`, `suite_hash=d9aba71935da9d48`):** `MultiResHoloGrid16K` v2 beats equal-byte PyTorch MLP **`2.27×` unclamped (`0.05173` vs `0.11757`)**, **`2.97×` `.handbook`-clamped (`0.03954`)**, Metal parity `max_err = 0.000000`, `9.03 Mq/s`.
- **Bare-Metal SexOS RTX 3070 (`GA104-B`):** `PASS total_ms = 719`, `136/136` + `152/152 wrong=0`, `tlas_update = 1.00/0.00 ms`.
- **Open Defects:**
  1. `HDR max_abs = 447.08` / `RMSE = 0.485` specular firefly spike on water/wet-sand pixels in `mv_w2_clean`.
  2. `5` unused billboard helper functions in `rt_proving_ground.rs` (`30 → 25` warnings).
  3. No translucent billboard compositing pass in `RayPipeline` (needed to render waterfall mist, rainbow spray, and campfire flames cleanly).
  4. `pipeline.rs` monolith is `11,048` LOC (compile-time bottleneck).

---

## Stage 2: `HORIZON_24x7` (12-Month Peak)
1. **Sub-`16 ms` (`>60 FPS`) `1080p` RaysHouse on Apple M5 & RTX 3070** — real game frames with `MultiResHoloGrid16K` v2 + `TurboPt` + `FusedDenoiser` + `PLOC++` + `SmsCaustics`.
2. **True Translucent Volumetric Pass** — Neptune waterfall mist, rainbow dispersion spray, campfire flames, and smoke integrated natively into `RayPipeline` post-G-buffer (no opaque square cards).
3. **Sub-`500 MB` `1080p` & Native `4K` <= `128 MiB` per binding** — tiling/half-res `CausalSurfaceEvalAux` + modular `pipeline/` crate split cutting incremental compile times in half.
4. **Verified Multi-OS Parity** — Apple M5 Metal + Bare-Metal SexOS RTX 3070 (`a1c609e89` staged) + Colab T4 `xirtus/soma#70` GPU latency numbers.

---

## Stage 3: `TIME_COMPRESSION` (Buckets)
| Tier | Item | Impact |
|---|---|---|
| **`NOW` (Wave 3, Serial `-j 4`)** | Kill `447.08` HDR firefly spike (`pipeline.rs` `firefly_threshold` / soft roll-off) + prune 5 unused billboard helpers in `rt_proving_ground.rs` + tighten `Soma` `MAE` | Clean `max_abs < 20`, `RMSE < 0.08`, `-5` warnings |
| **`NEXT_WAVE` (Wave 4)** | Add lightweight post-G-buffer translucent billboard/mist composite pass to `RayPipeline` and re-enable waterfall mist, rainbow spray, & flame tongues | Brings back full `waterfall-rainbow-mist` visual bar! |
| **`NEXT_WAVE` (Wave 4)** | Split `pipeline.rs` (`11,048` LOC) into `pipeline/{mod,soma_pass,turbo_pass,vram_pool,tests}.rs` | Cuts edit-test cycle & merge conflicts dramatically |
| **`TRUE_LONG_POLE`** | Stage `a1c609e89` on X17 bare-metal SexOS `/bin`; run `xirtus/soma#70` Colab T4 GPU latency notebook | External hardware / runner |

---

## Stage 4: `PREMORTEM` & `FLYWHEEL_MANDATE`
- **Top Killer (Already Hit Once!):** Running parallel `--release` Rust builds alongside other active `cargo` sessions triggers macOS memory pressure & Antigravity crash. **Hard Rule:** Run `cargo` strictly serial (`-j 4`, shared `target/`) whenever `ps` shows other `rustc`/`cargo` activity.
- **Flywheel Asset:** `scripts/check_rayshouse_wiring.py --strict` already enforces `0` islands, `0` counter-only toggles, `0` discarded bind groups, `5/5` exposure, and `1080p OVER: -`.
