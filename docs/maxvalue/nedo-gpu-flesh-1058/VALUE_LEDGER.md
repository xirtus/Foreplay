# MaxValue Portfolio Ledger — `nedo-gpu-flesh-1058` (`2026-12-29`)

- **Base:** Stacked cleanly on [`PR #1180`](https://github.com/xirtus/Foreplay/pull/1180) (`gemini/nedo-gpu-flesh-1058`)
- **EV Threshold:** `EV >= 10` (`EV = (User_Impact * Ecosystem_Unlock * Ship_Probability) / Critical_Path_Cost`)
- **Collision Radar:** `0` overlaps (`jiggle.rs`/`jiggle_gpu.rs`/`jiggle.wgsl` untouched for `#1191`; `Cargo.toml`/`Cargo.lock`/`attire.rs`/`wardrobe.rs` untouched for `#1071`).
- **Final Fresh `GAP_AUDITOR` Verdict:** **`SHIP (0 P0 / 0 P1)`**

## Ranked Portfolio Table

| Rank | Ticket / Slice | Route | Impact | Unlock | Prob | Cost | **EV** | Status | Verified Outcome |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`#1070` + `#1058` W1 + R1:** Real `NEDO0001` (`454 KB` `nedo_weights_v2.bin`) portable `vec4` WGSL GPU solver (`NedoNetGpu` + `NedoClothBatchGpu`) | `moonshot` + `amok` | 5 | 5 | 4.5 | 2.0 | **56.25** | **`SHIPPED`** | `100p fwd = 20.084 ms` TS (`51.9x` vs CPU NEON, `5.68x` vs v1), `moves = 0.00000000`, `grad_rel = 1.2e-7`, `pen = 0.0000 mm` |
| 2 | **`#1058` W2:** Wire M5 `DualBone16` (`16 B/bone`) + M4 GPU LOD + GPU muscle hook into `ResidentFleshBatchGpu` & `GameFleshBatch` | `kintsugi` + `amok` | 5 | 4.5 | 5.0 | 2.0 | **56.25** | **`SHIPPED`** | `360,048 B/f` w/ GPU muscles (`85x` cut vs `30.6 MB`), `0.973 ms` TS p50 (`20H/30M/50S`), `DualBone16 max <= 0.147 mm` |
| 3 | **`#1058` W4:** Kintsugi `Hanger::hang_multigrid` (`0` crossings on `t-shirt`, CFL coarse rate, cached `DOWN` poses, KE early-out) | `kintsugi` + `moonshot` | 4.5 | 4.0 | 4.0 | 1.5 | **48.00** | **`SHIPPED`** | `0/0` crossings across `18/18` sweep points (`779.8 ms` quiet, `1,171.3 ms` contended, `7.81x-8.03x` first, `6.32x-7.98x` swap) |
| 4 | **`#1058` W3 + R2:** Promote M6 `MovingMusclesBatchGpu` + full GPU `MuscleRig::read_at` (`13` joints, `30x taut`, `11` barriers, zero-CPU muscles) | `moonshot` + `amok` | 4.5 | 4.5 | 4.0 | 2.0 | **40.50** | **`SHIPPED`** | **`0.9964 ms` TS p50 (`48.74x` vs CPU, `2.67x` vs v1)**, `stretch = 0.005170`, `effort = 0.001378`, `thick = 0.006051`, **`GO`** |
| 5 | `#1001` Real Nature `animal.rs` rebase | `kintsugi` | 3.0 | 3.0 | 4.0 | 2.0 | 18.00 | `QUEUED` | Next portfolio wave |
| 6 | `#1052` Powder ray tracer `< 1000 ms` | `moonshot` | 4.0 | 3.0 | 3.5 | 2.5 | 16.80 | `MERGED` (`#1211`) | Landed by sibling Neon thread |
| 7 | `#987`/`#976` x17 RTX / SexOS queue | `kintsugi` | 4.0 | 4.0 | 2.0 | 3.0 | 10.67 | `TRUE_LONG_POLE` | Blocked on x17 hardware (`#958`) |

## Honesty Guardrails
- All GPU timings captured on **Apple M5 (Metal UMA)** — RTX 3070 remains unmeasured until `#958` runs on x17.
- Strict `#![forbid(unsafe_code)]`, `MPL-2.0` runtime boundary, `wgpu::Limits::default()` (`<= 8` storage buffers/stage, `<= 16,384 B` SRAM, no `shader-f16`).
