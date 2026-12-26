# Frontier Reasoning & Verified Trajectory — RaysHouse Wave 6 AMOK (100% Geometry + 1-Submit Frame)

- **Timestamp:** `2026-12-26T00:50:00Z`
- **Workspace:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (branch `super-persona-wip-2026-12-21`)
- **Mode:** ENGINE R&D (`foreplay-render` `MPL-2.0` `#![forbid(unsafe_code)]`, `foreplay-player` Fernbank `1080p` showcase)

## 1. Task & Context
Execute AMOK Wave 6 closing the top P2 items from Round 2 `GAP_AUDITOR`:
1. `soma_fwht_kivi.rs`: clamp `[-65504, 65504]` before `pack2x16float` (zero f16 `Inf`) + `Fwht64TemporalGpuRunner` + live Metal firefly/NaN parity test.
2. `soma_xnor_cull.rs`: empty/OOB hardening + `XnorPrefilterGpuRunner` + live Metal Top-K parity test.
3. `pipeline.rs`: lift `TurboPT` `65,536`-tri cap to `524,288` (`100%` of Fernbank's `367,883` tris, dynamically bounded by `MAX_SAFE_STORAGE_BINDING_BYTES`) + fuse `execute_pre_tonemap` `queue.submit()` calls (`4 → 2` textual, `1` runtime GPU submit when `!use_sr`).

## 2. Step-by-Step Reasoning (`reasoning_summary`)
- Kept edits strictly disjoint across 3 parallel subagents with zero parallel `--release` builds (`16` external `rustc` processes active on the Mac).
- Verified `GpuPathTriangle` is `144 B` (`9 × vec4<f32>`), so `367,883` Fernbank tris occupy `50.52 MiB` and `233,319` BVH2 nodes occupy `7.12 MiB` — comfortably under the `128 MiB` storage binding ceiling.
- Fixed one `const` `.min()` compile error in `pipeline.rs:8439` (`repaired: true`) using a `const if` expression (`MAX_TURBO_TRIS_BY_BYTES` / `MAX_TURBO_TRIS_SAFE`). Zero errors in `soma_fwht_kivi.rs` or `soma_xnor_cull.rs`.
- Visually verified `wave6_amok/{baseline_1080p.png, moonshot_1080p.png, diff_x8_1080p.png}` via `read_file`: clean, smooth, blotch-free waterfalls, pool, mist, rainbow arc, and campfire flame.

## 3. Exact Actions & Observations
- **Modified:** `crates/foreplay-render/src/rays_house/{soma_fwht_kivi.rs, soma_xnor_cull.rs, pipeline.rs}`, `docs/amok/rays-house/live_wire_review.html`, `docs/maxvalue/rays-house/VALUE_LEDGER.md`
- **Observed:**
  - `fwht64_kivi_gpu_matches_cpu_on_firefly_temporal_batch`: **PASS** on Apple M5 Metal (`250.0` firefly, `±100,000` spikes, `NaN`).
  - `xnor_popcnt_gpu_matches_cpu_top_k_64`: **PASS** on Apple M5 Metal (256 candidates, `top_k=32`, `count=0`, `top_k=0`).
  - `fernbank_island --rt-ab-moonshots docs/amok/rays-house/assets/captures/wave6_amok`: **`tri_count=367,883` (`100%` of scene)**, **`bvh_node_count=233,319`**, **`total_rays=237,162` (`-31.5%` vs W4)**, **`HDR MAE=0.03141` (new low)**, **`HDR RMSE=0.08958` (new low)**, `luma=0.1821`, `speedup_p50_x=2.12×` (`70.92` vs `150.42 ms` under external machine load), **`all_passed=true`**.

## 4. Verifier Gate (`verifier`)
- **Command:** `cargo test --release -j 2 -p foreplay-render rays_house:: -- --nocapture && cargo run --release -j 2 -p foreplay-player --bin fernbank_island -- --rt-ab-moonshots docs/amok/rays-house/assets/captures/wave6_amok && python3 scripts/check_rayshouse_wiring.py --strict`
- **Observed Result:** `passed: true` (`exit 0`)
  - `rays_house::`: **`125 passed; 0 failed; 1 ignored`**
  - `fernbank_island`: **`all_passed=true`**
  - `check_rayshouse_wiring.py --strict`: **`Gate verdict: PASS`** (`18/18` wired, `0` islands, `queue.submit()=2`, `Soma-Honesty: PASS`)
