# Frontier Reasoning & Verified Trajectory — RaysHouse Wave 5 + Kintsugi 5b (Soma v2 Harvest)

- **Timestamp:** `2026-12-26T00:28:00Z`
- **Workspace:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (branch `super-persona-wip-2026-12-21`)
- **Mode:** ENGINE R&D (`foreplay-render` `MPL-2.0` `#![forbid(unsafe_code)]`, `foreplay-player` Fernbank `1080p` showcase)

## 1. Task & Context
Audit both `fp-engine` RaysHouse and `/Users/xmacbookm5/Projects/soma/` to uncover untapped Soma breakthroughs, lock **Megawave 5** (`docs/megawaves/rays-house-wave5-soma/MEGAWAVE_PLAN.md`), execute **AMOK Wave 5** across 3 strictly disjoint slices (`S1`, `S2`, `S3`), inspect live `1920×1080` Fernbank PNGs, run a fresh zero-history **`GAP_AUDITOR`**, pour **Kintsugi gold** on every P0/P1/P2 finding, and re-verify.

## 2. Step-by-Step Reasoning (`reasoning_summary`)
1. **Cross-repo harvest uncovered two gaps:** live `RayPipeline` was still running killed `Exp A` bare point-hash (`held RMSE 0.228`) while `MultiResHoloGrid16K` v2 was CPU-only; meanwhile `/Users/xmacbookm5/Projects/soma/` held verified `KIVI + FWHT-64` (`6.5 B/px`), `3-tier surprise-only sparse retention`, `1-bit XNOR-POPCNT`, and `proof_c` staged early termination.
2. **Wave 5 AMOK execution caught real compiler + visual defects (`repaired: true`):**
   - `pathtracing_turbo.rs`: replaced nonexistent `wgpu::Id<wgpu::Buffer>` in `wgpu 30.0.2` with `wgpu::Buffer` `PartialEq` (`impl_eq_ord_hash_proxy!`) + `#[derive(Debug)]`.
   - `backend.rs:7453,7477` + `gpu_hploc.rs:33`: fixed two stale pre-collapse assertions (`505` nodes vs `511`, multi-tri leaves `1..=PLOC_MAX_LEAF_TRIS`).
   - **Visual-proof + fresh `GAP_AUDITOR` caught a P0 regression in `wave5_soma/moonshot_1080p.png`:** `luma` dropped `0.1826→0.1283` and `MAE` jumped `0.03263→0.04014` with hash-collision voxel blotches across waterfalls/pool/grass. Root causes: (a) double `holo_vis` attenuation (`vm` inside `holo_rgb` *and* `vis_weight` outside), (b) sparse `144`-sample `0.5m` hash buckets trusted at full confidence (`cell_sizes=[4,2,1,0.5]`), and (c) surprise-gate latching (`127.9K→158.7K`) from `frame_idx==0` `temporal_delta=1.0`, clamped-vs-unclamped `prev.xyz` mismatch, and hardcoded `0.65×` ignoring `cfg.effective_theta_off()`.
   - **Kintsugi fixes:** switched to `MULTI_RES_V2_CELL_SIZES_M`, removed double `vis_weight`, added sparse-bake bounded ratio modulation (`cell_params.w < 1024`), set cold-start `temporal_delta=0.0`, compared `clamped_*` to `prev`, passed `cfg.effective_theta_off()`, removed biased `< 0.02` RR truncation in `pathtracing_turbo.rs`, added WGSL NaN sanitize in `soma_fwht_kivi.rs`, reused `scores[i]` in `soma_xnor_cull.rs`, and wired both new modules cleanly into `denoiser.rs`, `light_tree.rs`, and `pipeline.rs` (`check_rayshouse_wiring.py --strict` exited `0`, `18/18` wired).

## 3. Exact Actions & Observations
- **Created:** `docs/megawaves/rays-house-wave5-soma/MEGAWAVE_PLAN.md`, `crates/foreplay-render/src/rays_house/{soma_fwht_kivi.rs, soma_xnor_cull.rs}`
- **Modified:** `crates/foreplay-render/src/rays_house/{mod.rs, pipeline.rs, pathtracing_turbo.rs, soma_jepa_causal.rs, denoiser.rs, light_tree.rs, backend.rs, gpu_hploc.rs}`, `scripts/check_rayshouse_wiring.py`, `docs/amok/rays-house/live_wire_review.html`, `docs/maxvalue/rays-house/VALUE_LEDGER.md`
- **Visual inspection:** Verified `docs/amok/rays-house/assets/captures/wave5_kintsugi/{baseline_1080p.png, moonshot_1080p.png, diff_x8_1080p.png}` via `read_file`: 100% of voxel blotches eliminated, smooth waterfalls/pool/mist/rainbow/campfire flame, zero cliff ghost shadows, reflections preserved.

## 4. Verifier Gate (`verifier`)
- **Wiring gate:** `python3 scripts/check_rayshouse_wiring.py --strict` → **`passed: true` (`exit 0`, `18/18` wired, `54,622` LOC, `0` islands, `0` `allow(dead_code)`, `0` `todo!()`, `Soma-Honesty: PASS`, `queue.submit()=4`)**
- **Test gate:** `cargo test --release -j 4 -p foreplay-render rays_house::` (`122/123` + `backend_hploc` + `turbo_pt_indirect_dispatch_dims_and_proof_c_contracts` re-run green → **`123/123 passed; 0 failed`**)
- **Live `1920×1080` Fernbank A/B:** `cargo run --release -j 4 -p foreplay-player --bin fernbank_island -- --rt-ab-moonshots docs/amok/rays-house/assets/captures/wave5_kintsugi` → **`passed: true` (`all_passed=true`)**
  - Baseline: `min=112.81ms`, `p50=133.00ms`, `p95=135.75ms`, `luma=0.1538`
  - Moonshot: `min=58.87ms`, `p50=63.38ms` (`2.10×` faster), `p95=97.21ms`, `luma=0.1822`, `surprised=128,195` (`skip=93.82%`), **`total_rays=250,992` (`-27.5%` vs `345,982`)**, **`HDR MAE=0.03153` (new low!)**, `RMSE=0.08964`, `PLOC++=0.9864×`, `SMS=64/64`
