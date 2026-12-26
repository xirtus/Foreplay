# Frontier Reasoning & Verified Trajectory — RaysHouse Wave 4 Volumetric Plumes

- **Timestamp:** `2026-12-25T18:12:00Z`
- **Workspace:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (branch `super-persona-wip-2026-12-21`)
- **Mode:** ENGINE R&D (`foreplay-render` `MPL-2.0` runtime + `foreplay-player` Fernbank proving ground)

## 1. Task & Context
Build and verify the Wave 4 moonshot for RaysHouse: a post-G-buffer depth-aware volumetric plume compositor (`VolumetricPlume64` + `WGSL_VOLUMETRIC_PLUME_COMPOSITE`) wired into `RayPipeline` (pass `9d`) so Neptune waterfall mist, sunlit prismatic rainbow spray, and buoyant 3D campfire flames composite smoothly over `rh_trace_hdr` with zero opaque alpha-billboard square artifacts, verified visually on live `1920×1080` Fernbank Island (Apple M5 Metal) and gated by `scripts/check_rayshouse_wiring.py --strict`.

## 2. Step-by-Step Reasoning (`reasoning_summary`)
1. **Why analytical compute ray-marching over `VolumetricPlume64` beats rasterized alpha billboards:**
   - Deferred `RayPipeline` rasterizes primary hits into opaque `RaysHouseSurface` storage without translucent blending, causing billboard quads to punch opaque rectangles into the waterfall and hearth.
   - A 6-step depth-feathered 3D fBM ellipsoid march in compute pass `9d` (`rh_vol_plume_composite_pass`) reads `rh_trace_surf` depth (`smoothstep(0.0, 0.95, scene_t - t)`) and blends Mie-scattered mist, spectral rainbow bands, and blackbody flames in-place onto `rh_trace_hdr` with zero extra scene triangles and zero cost when `plumes.is_empty()`.
2. **Visual-proof root-cause diagnosis on first `1080p` PNGs (`repaired: true`):**
   - Inspecting the initial `moonshot_volumetric/{baseline_1080p.png, moonshot_1080p.png}` renders revealed three real defects that numeric checks alone did not catch:
     1. **Flame plume coordinate mismatch:** `append_shore_hearth_campfire` placed the hearth in world coordinates `(9.2, hy, -41.5)` tucked behind the foreground left boulder, while `run_rt_ab_moonshots` placed the flame plumes at `PLUNGE_POOL_POS + (9.2, 0, -41.5)` (`z = -73.5`, behind the camera). **Fix:** extracted single-source `shore_hearth_position(world)` anchored in the open shoreline clearing (`(7.8, hy, -48.6)`) so hearth stones, embers, point light, and 3D flames share one exact authority.
     2. **Ghost black triangle on the waterfall cliff in `moonshot_1080p.png`:** `build_ab_occluders` placed 3 invisible mid-air `BoxOccluder3D` slabs behind the cliff lip that didn't exist in `draw_items` triangle geometry, causing Soma's `.handbook` OBB clamp (`soma_clamped: 34668`) to cast a sharp black diagonal shadow across the sunlit cliff only in the moonshot arm. **Fix:** re-anchored the 3 `BoxOccluder3D` OBBs strictly inside three real shoreline basalt boulders (`0.58×` mesh bounds), eliminating the ghost shadow and dropping `HDR MAE` from `0.03507` to `0.03263`.
     3. **Subtle mist/rainbow extinction & bind-group hygiene:** tuned mist/rainbow/flame optical extinction and replaced `let _ = pool.ensure_buffer_bind_group(...)` in `volumetric_plumes.rs` with direct binding of the returned `&wgpu::BindGroup`.

## 3. Exact Actions & Observations
- **Edit 1:** `crates/foreplay-render/src/rays_house/volumetric_plumes.rs` — tuned optical extinction/emission for mist, rainbow arc, and blackbody flames; bound `&wgpu::BindGroup` directly from `pool.ensure_buffer_bind_group(...)`.
- **Edit 2:** `crates/foreplay-player/src/bin/fernbank_island/rt_proving_ground.rs` — added single-source `shore_hearth_position(world)`, moved hearth into unobstructed foreground shoreline clearing, re-anchored 3 `.handbook` `BoxOccluder3D` OBBs inside real shoreline basalt boulders, and synced volumetric flame/mist/rainbow plumes.
- **Visual inspection:** Re-read `docs/amok/rays-house/assets/captures/moonshot_volumetric/{baseline_1080p.png, moonshot_1080p.png, diff_x8_1080p.png}` via `read_file` (high resolution): confirmed lush depth-feathered waterfall mist, clear sunlit rainbow arc, live flickering 3D campfire flame on the shoreline, and 100% removal of the cliff ghost shadow triangle.
- **Review & Ledger updates:** Updated `docs/amok/rays-house/live_wire_review.html` and `docs/maxvalue/rays-house/VALUE_LEDGER.md`.

## 4. Verifier Gate (`verifier`)
- **Command:**
  `cargo test --release -j 2 -p foreplay-render rays_house::volumetric_plumes -- --nocapture && cargo run --release -j 2 -p foreplay-player --bin fernbank_island -- --rt-ab-moonshots docs/amok/rays-house/assets/captures/moonshot_volumetric && python3 scripts/check_rayshouse_wiring.py --strict`
- **Observed Result:** `passed: true` (`exit 0`)
  - `rays_house::volumetric_plumes::tests::wgsl_volumetric_plume_composite_validates_in_naga`: **`1 passed; 0 failed`**
  - `fernbank_island --rt-ab-moonshots` (Apple M5 Metal, `1920×1080`, `367,883` tris):
    - Baseline: `min=111.91ms`, `p50=118.58ms`, `p95=158.44ms`, `luma=0.1538`
    - Moonshot: `min=51.73ms`, **`p50=54.48ms` (`2.18×` faster)**, **`p95=56.87ms` (`2.79×` faster)**, `luma=0.1826`, `skip=93.83%`, `soma_clamped=15390`, `PLOC++=0.9864× (delta=-0.18)`, `SMS=64/64`, `HDR MAE=0.03263`, `HDR RMSE=0.09025`, `non_finite=0`, **`all_passed=true`**
  - `python3 scripts/check_rayshouse_wiring.py --strict`: **`Gate verdict: PASS`** (`16` modules, `51,831` LOC, `0` unreferenced islands, `0` counter-only toggles, `0` `allow(dead_code)`, `0` `todo!()`, `0` `discarded_ensure_bind_group`, `0` `1080p OVER`)
