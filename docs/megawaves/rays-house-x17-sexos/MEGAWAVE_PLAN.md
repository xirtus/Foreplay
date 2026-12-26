# MEGAWAVE PLAN — Rays House × Bare-Metal SexOS RTX 3070 (`GA104-B`)

- **Slug:** `rays-house-x17-sexos`
- **Date:** 2026-12-24
- **Mode:** Chained `/moonshot /kintsugi /megawave`
- **Verified Anchors (Measured, NOT Projected):**
  - **macOS Apple M5 (Metal, `WgpuRayQuery`, `--release`):** `134/134` tests green (`0` warnings), `fernbank_island --rt-verify` `all_passed=true | M1=true M2=true M3=true`, `1080p` RT+GI+Denoise as fast as **`0.37 ms`** (`plunge_pool_caustics`).
  - **Bare-Metal SexOS RTX 3070 Laptop (`GA104-B`, `8 GiB`, `NVK NV174` Mesa 25.0.3, Vulkan `1.4.363`, `as=1 rq=1 bda=1` via `tether`):** **`[rayshouse.rq] PASS total_ms=702`** · `step=1 opaque hits=136/136 wrong=0 (build=89.00ms, trace=1.00ms)` · `step=2 tlas_update hits=152/152 wrong=0 (build=1.00ms, trace=0.00ms)`.
  - **Live Kintsugi Crack Reproduced on X17:** `nvk_sexos_rayquery_check` stops at `step=smoke_build result=-4` (`VK_ERROR_DEVICE_LOST`), while `rays-house-rq` passes on the exact same GPU/driver.

---

## 1. Repetition & Toil Radar (Flywheel Candidates)
1. Repeated manual `tether_host.py send` + `sleep` + `hw std.out` parsing on X17 SexOS → **Automate into `scripts/rays_house_tether_bench.py`** (Factory Asset!).
2. Repeated `create_bind_group()` descriptor churn in `pipeline.rs` / `backend.rs` → **Collapse into persistent BDA/handle table**.
3. Single-threaded CPU BVH2 builds slowing procedural/splat/destruction updates → **Move to parallel GPU H-PLOC / PLOC++ builder**.

---

## 2. Concrete 12-Month Peak (`HORIZON_24x7`)
- **End-State Capabilities:**
  1. Sub-**1.0 ms** `1080p` full RT+GI+Denoise on bare-metal SexOS RTX 3070 (`sex-satin` + `NVK NV174` / `Bobbin` `sm_86`) and Apple M5 Metal — beating commercial engines' hardware-RT GI and many-light systems by `>= 2×` on p95 GPU frame time.
  2. Zero-syscall persistent mailbox frame loop (`< 5 µs` CPU submit/frame) + zero-bounce NVMe → BAR1 `DgfBlock128` streaming (`p99 < 50 µs` software scheduling).
  3. Real-time **1–4 spp SDS caustics** via GPU Specular Manifold Sampling (SMS) seeded by sparse caustic photon hash.
  4. **100%** live `Soma-Hologram RT` (`16 KiB` `f16x2` lobe + `room_id` + `.handbook`) and `PathTracing Turbo` (GPU `BVH2` + `light_cdf` + Hero-Wavelength MIS) driving real `fernbank_island` scenes.
- **Self-Built Factory (Meta-Leverage):** `scripts/rays_house_tether_bench.py` — 1-command remote SexOS bare-metal RT/compute/TTU benchmark & log parser updating JSON receipts automatically.
- **Stack Sovereignty:** Replace per-pass `wgpu` bind-group validation and CPU recursive BVH builds with our own `MPL-2.0` `TlasBvh2` / GPU `H-PLOC` + `sex-satin` / `sex-bobbin` ABI.

---

## 3. Time Compression (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)
| Tier | Item | Impact × Mult / Spine | Action |
|---|---|---|---|
| **`NOW`** | **Factory Asset:** `scripts/rays_house_tether_bench.py` | High / Tiny | Build & verify live against X17 `tether` |
| **`NOW`** | **Kintsugi Crack:** Root-cause `nvk_sexos_rayquery_check` `smoke_build result=-4` vs `rays-house-rq` | High / Small | Read-only audit in `/Users/xmacbookm5/Projects/Sex` + exact `KINTSUGI_RECEIPT` |
| **`NOW`** | **Moonshot Spec:** `S0` contract for **GPU H-PLOC CWBVH8 + Persistent BDA + SMS Caustics** | Very High / Small | Scout 2 locks zero-`unsafe` `MPL-2.0` WGSL/Rust signatures |
| **`NOW`** | **Live X17 Sweep:** Measure `nvk_sexos_speed_check` + `rays-house-rq` via new factory tool | High / Tiny | Real bare-metal RTX 3070 receipt |
| **`NEXT_WAVE`** | Implement GPU H-PLOC / PLOC++ builder & Persistent BDA table in `foreplay-render` | Very High / Medium | Unlocks `50–150M tris/s` builds & `3×` lower encode CPU |
| **`NEXT_WAVE`** | Wire `soma_hologram_enabled` + `turbo_pt_enabled` into `fernbank_island` CLI flags | High / Small | Side-by-side live visual captures |
| **`TRUE_LONG_POLE`** | Windows D3D12 & Linux Vulkan physical hardware runs | Medium / External | Run existing `--rt-verify` once X17 reboots to Win/Linux |
| **`TRUE_LONG_POLE`** | Native `sex-satin` zero-syscall `sm_86` RT without Mesa NVK | Very High / Hardware | Today probe: `bobbinsuite` + `nvk_sexos_speed_check` on X17 |

---

## 4. Adversarial `PREMORTEM` (Before Locking `S0`)
1. **Risk:** Sending a device-losing binary (`smoke_build result=-4`) repeatedly hangs the X17 RTX 3070 GPU.
   - *Prevention:* Factory tool runs read-only/proven binaries by default (`rays-house-rq`, `nvk_sexos_speed_check`), gates risky probes behind explicit flags with timeout.
2. **Risk:** Cross-repo edits in `/Users/xmacbookm5/Projects/Sex` break the running X17 image.
   - *Prevention:* Strictly **read-only** diagnosis in `/Users/xmacbookm5/Projects/Sex` until user explicitly authorizes editing `Sex`.
3. **Risk:** Unbenchmarked GPU H-PLOC / SMS regressions hurt Apple M5 Metal `0.37 ms`.
   - *Prevention:* Keep behind opt-in feature/toggle + `--release` `black_box` Gate 2 falsification micro-benches.

---

## 5. Slice DAG (`WAVE_HANDOFF`)
- **Live Probe:** `nvk_sexos_speed_check` over `tether` on X17 RTX 3070.
- **Scout K (Kintsugi):** Diagnose `nvk_sexos_rayquery_check` `smoke_build result=-4` (read-only in `/Users/xmacbookm5/Projects/Sex`).
- **Scout M (Moonshot):** Produce lean `S0` contract for `GPU H-PLOC` + `Persistent Bindless BDA` + `SMS Caustics` in `fp-engine`.
- **Factory Slice F1:** Author `scripts/rays_house_tether_bench.py` (`MPL-2.0` / `GPL-3.0-only` tool script) and verify it live against X17 `tether`.
