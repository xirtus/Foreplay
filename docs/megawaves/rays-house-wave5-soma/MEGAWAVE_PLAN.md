# MEGAWAVE 5 PLAN — Soma v2 × RaysHouse (`Kintsugi` + `Moonshot` + `AMOK`)

> **Date:** `2026-12-25` · **Mode:** `ENGINE R&D` (`MPL-2.0`, `#![forbid(unsafe_code)]`, zero new `unsafe`)  
> **Host:** Apple M5 Metal (`10` cores, `16 GiB` RAM, serial `cargo -j 4` on shared `target/` — no parallel `--release` builds)  
> **Current Baseline (Wave 4 Verified):** `1920×1080`, `367,883` tris, `p50=54.48 ms` / `p95=56.87 ms` (`2.18×` / `2.79×` vs `118.58 / 158.44 ms` baseline), `HDR MAE=0.03263`, `RMSE=0.09025`, `skip=93.83%`, `check_rayshouse_wiring.py --strict`: `PASS (16/16)`.

---

## 1. `REALITY_ANCHOR` (What Is Broken / Un-Harvested Today)
1. **Live GPU runs killed `Exp A` bare point-hash:** `pipeline.rs:608-688` still queries discrete point-hash `HolographicEgmLobe16KPackedF16` (`held RMSE 0.228`), while **`MultiResHoloGrid16K` v2** (`2.27×–2.97×` vs equal-byte MLP) is only blended CPU-side and never uploaded to GPU.
2. **`.handbook` kills reflections on shadowed surfaces:** `pipeline.rs:724-731` clamps entire `hdr_io[idx]` to `albedo * 0.05` on direct-sun occlusion.
3. **Uncompacted TurboPT dispatch wastes `93.83%` of threads:** Launches `240×135=32,400` WGs (`2.07M` threads) when only `127,932` pixels are surprised.
4. **Redundant `16 KiB` lobe reload on sky-only tiles + `5` serial `queue.submit()`/frame** inside `execute_pre_tonemap`.
5. **Native `4K` `128 MiB` binding wall (`3.29 GiB` total)** forces `0.5026×` downscale (`1930×1086`).
6. **Untapped Soma breakthroughs in `/Users/xmacbookm5/Projects/soma/`:** `KIVI + FWHT-64` (`+0.76%` @ `4.5b` vs Q8_0 `+3.27%`), `3-tier surprise-only sparse retention` (`52×–320×`), `1-bit XNOR-POPCNT` Hamming pre-filter (`32×`), `proof_c` staged early-termination (`2.70×`), `ConU` uncertainty gating (`AUROC 0.729`), `Looped-Organ K=3` denoiser (`0` extra KV).

**Repetition & Toil Radar:** Repeatedly discovering unwired modules, killed-prototype regressions, redundant `queue.submit()` calls, and sky-unaware `var<workgroup>` reloads manually during reviews → automate directly inside `scripts/check_rayshouse_wiring.py` (`FLYWHEEL_MANDATE`).

---

## 2. `HORIZON_24x7` (12-Month Peak Compressed)
- **End-State:** Native `4K` RaysHouse runs sub-`128 MiB` per binding via `KIVI + FWHT-64` INT4/INT3 tile compression + 4 FP16 sinks; live GPU `MultiResHoloGrid16K` v2 + Woodshop `.handbook` replaces 90–95% of coherent ray work with `0` light leaks and `0` killed reflections; indirect-compacted GPU path tracer removes the `65,536`-tri cap via `gpu_hploc`/`ray_query`; `XNOR-POPCNT` pre-filters ReSTIR GI/VPL candidates at `1 bit/dim`.
- **Self-Built Factory:** Automated `scripts/check_rayshouse_wiring.py --strict` enforcing Soma-honesty invariants (no live `Exp A` regression, `queue.submit()` budget, sky early-out guard, `1080p`/`4K` binding audit).
- **Stack Sovereignty:** Zero external neural-cache/denoiser SDKs; 100% pure-Rust `#![forbid(unsafe_code)]` + Naga-validated WGSL running on Metal, Vulkan, DX12, and bare-metal SexOS.

---

## 3. `TIME_COMPRESSION` (NOW / NEXT_WAVE / TRUE_LONG_POLE)

| Tier | Item | EV (`I×E×P/C`) | Concrete Acceptance Gate |
|---|---|---:|---|
| **`NOW` (Wave 5)** | **S1:** `soma_fwht_kivi.rs` (`KIVI+FWHT-64` + 4 FP16 sinks) + `soma_xnor_cull.rs` (`1-bit XNOR-POPCNT`) + fix `epps_pulley_sigreg_loss` Box–Muller | `50.0` / `40.0` | Naga WGSL valid; `--release` falsification proves `FWHT-64` beats naive INT4 on fireflies & `32→8 B/px`; `XNOR` recall ≥95% @ Top-K |
| **`NOW` (Wave 5)** | **S2:** `pathtracing_turbo.rs` indirect-dispatch worklist compaction (`3-tier surprise-only`) + `proof_c` bounce-1 RR termination | `50.0` | Zero wasted threads on skipped px (`1.95M` eliminated); exact `traced`/`skipped` counters; faster `1080p` `p50` |
| **`NOW` (Wave 5)** | **S3:** `pipeline.rs` swap live `Exp A` → `MultiResHoloGrid16K` v2 on GPU + direct-only `.handbook` + `room_id` + hysteretic surprise + sky-tile skip + fuse `queue.submit()` + `FLYWHEEL` wiring check | `62.5` / `40.0` | `MAE ≤ 0.03263` (or cleaner reflection parity), `p50 < 54.48 ms`, `check_rayshouse_wiring.py --strict` PASS |
| **`NEXT_WAVE` (Wave 6)** | Wire `soma_fwht_kivi` into `TemporalMemory8Ch` for native `4K` sub-`128 MiB`; lift `65,536`-tri cap via `gpu_hploc`/`ray_query`; wire `soma_xnor_cull` into `m2_spatial`/ReSTIR GI; `Looped-Organ K=3` denoiser | `32.0–40.0` | Native `4K` `trace_scale=1.0` with `0` binding overflows; full `367,883` tris traced |
| **`TRUE_LONG_POLE`** | Bare-metal X17 SexOS stage of `/tmp/sex-nvk-fix` (`a1c609e89`); Colab T4 GPU latency check for `xirtus/soma#70`; `pipeline.rs` monolith split | External | Today probes exist (`x17_rayshouse_rq_receipt.json`, `soma_jepa_rayshouse_colab_bench.ipynb`) |

---

## 4. `PREMORTEM` (`Ashizukai` — Before Fan-Out)
1. **Parallel `--release` builds crash Antigravity (`16 GiB` RAM).** *Prevention:* Subagents edit strictly disjoint files and run NO `cargo --release` builds; main orchestrator merges `mod.rs` and runs **one serial `cargo -j 4`** build/test/capture.
2. **Dead-island regression in `check_rayshouse_wiring.py --strict`.** *Prevention:* `S1` exports new modules; `S0`/merge wires `pub mod` + live GPU/test references in `pipeline.rs`/`mod.rs` so `0` unreferenced islands remain.
3. **`MultiResHoloGrid16K` v2 GPU query slows `soma_fused` (32+24 trilinear taps vs 16 hash taps).** *Prevention:* Sky-tile early-out BEFORE `wg_grid` load + benchmark honestly on live `1080p` Fernbank A/B; keep whichever wins or fuse 2-level coarse+fine on low-gradient pixels.
4. **Indirect dispatch buffer sizing/barrier bug in `pathtracing_turbo.rs`.** *Prevention:* Clamp indirect workgroup count cleanly, zero-clear counter inside the same command encoder, verify `traced_pixels + skipped_pixels == width * height` in `ab_scorecard.json`.

---

## 5. `WAVE_HANDOFF` (Strictly Disjoint Slice DAG → `AMOK` Wave 5)
- **`S0` (Locked):** `MultiResHoloGrid16K` (`4,096 × u32 = 16,384 B`, offsets `0/3712/4048/5968/6864/7760/8144`), `execute_turbo_pt_pass` external signature unchanged, `MAX_SAFE_STORAGE_BINDING_BYTES = 128 MiB`.
- **`S1`:** `crates/foreplay-render/src/rays_house/{soma_fwht_kivi.rs, soma_xnor_cull.rs, soma_jepa_causal.rs}` (NO `mod.rs` / `pipeline.rs`).
- **`S2`:** `crates/foreplay-render/src/rays_house/pathtracing_turbo.rs` (NO `mod.rs` / `pipeline.rs`).
- **`S3`:** `crates/foreplay-render/src/rays_house/pipeline.rs` + `scripts/check_rayshouse_wiring.py` (NO `soma_*.rs` / `pathtracing_turbo.rs`).
- **Merge + Verify (Orchestrator):** Wire `mod.rs` + `pipeline.rs` re-exports if needed, run serial `cargo test --release -j 4 -p foreplay-render rays_house`, run `fernbank_island --rt-ab-moonshots docs/amok/rays-house/assets/captures/wave5_soma`, inspect real `1080p` PNGs, run **fresh zero-history `GAP_AUDITOR`**, pour **Kintsugi gold** on every P0/P1 crack, and re-verify!
