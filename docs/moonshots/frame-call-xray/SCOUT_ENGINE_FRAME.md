# Scout 2 — Engine Frame-Call X-Ray (`SCOUT_ENGINE_FRAME.md`)

> **Auditor:** Scout 2 (`frame-call-xray` `/moonshot` read-only static source audit)
> **Repo:** `` (active WIP untouched; no `cargo build`/`test` executed)
> **Scope:** `unified_pipeline.rs` ↔ `rays_house/{pipeline,backend,denoiser,causal_matsynth,haar_nrc}.rs` ↔ `fernbank_island{,.rs,/renderer.rs,/rt_proving_ground.rs}` ↔ `gpu_visbuf_3dgs_sr.rs` ↔ `visbuf_pipeline.rs` ↔ `tessera.rs` ↔ `fluid_flux_exact_gpu.rs` ↔ `nanite_compressed_visbuf.rs` ↔ `gpu_scratch.rs`

---

## 1. Grounded Baseline Summary (Wave 1–7 Measured Numbers & Already-Fixed Graveyard)

### Verified `--release` Baseline Numbers (`docs/moonshots/rays-house/BASELINE.md`, `docs/maxvalue/rays-house/VALUE_LEDGER.md`)
Hardware: **Apple M5 (Metal, IntegratedGpu, `wgpu 30.0.2`)** & **SexOS RTX 3070 Laptop (`NVK NV174`, Vulkan `1.4.363`)**.

| Metric | Measured Value | Source |
|---|---|---|
| Fernbank `1920×1080` (`367,883 / 367,883` tris, `237,162` rays) | `HDR MAE=0.02117` (down from `0.03141`), `RMSE=0.08267` (from `0.08958`), `mean_luma=0.1491` (vs `0.1538`) | `VALUE_LEDGER.md` |
| Water/glass caustics (`turbo_pt_stats.caustic_hits`) | `0 → 5,948` live hits (`1.33` water / `1.5` glass IOR) | `VALUE_LEDGER.md` |
| `rays_house` honesty gate | `21/21` WIRED (`60,258` LOC, `0` islands), `134/134` tests PASS, `queue.submit()=2` textual inside `execute_pre_tonemap` (`1` runtime `!use_sr`) | `VALUE_LEDGER.md`, `MEGAWAVE_PLAN.md` |
| `handle_table` (`PersistentBindTable`, 128 handles) | `min=83 / p50=250 / p99=458 ns/frame`, `0` rebuilds after frame 0 | `BASELINE.md` |
| `sasos_world_slab` (`DemandPagedRayFaultRing`) | `min=4.42 / p50=6.21 / p99=46.83 µs/frame` | `BASELINE.md` |
| `soma_hologram_rt` (`N=640`, `16 KiB` `packed_f16`) | `14.47 Mqueries/s`, `rmse=0.24035`, `p50=42.46 µs` (`MultiResHoloGrid16K` v2: `11.42 Mqueries/s`) | `BASELINE.md`, `VALUE_LEDGER.md` |
| `light_tree` (`node_importance_brdf_cone` / `export_gpu_entries`) | `90.57 Mnodes/s` / `0.50–1.33 µs` | `BASELINE.md` |
| `gpu_hploc` (`build_ploc_bvh2_cpu`) | `PLOC++ SAH=13.6872` vs `15.7585` (`ratio=0.8686`) | `BASELINE.md` |
| Wave 7 standalone modules (parity PASS, **not yet dispatched in `execute_pre_tonemap`**) | `soma_had8_nrc` (`dispatch(8,1,1)`, `3,552 B` shmem), `soma_looped_cfg_denoise` (`128 B` block, `K=3`), `soma_procrustes_delta` (`44 B / 8 px = 5.5 B/px`, `43.51 MiB` @ 4K) | `VALUE_LEDGER.md`, `pipeline.rs:4643–4697` |
| SexOS RTX 3070 physics floor (`tether`) | `410.6 GB/s` VRAM (`91.8%` peak), `11.58 TFLOP/s` FP32 (`95%` Ampere peak); `[rayshouse.rq] PASS total_ms=702` | `BASELINE.md` |
| 1080p / 4K per-binding ceiling (`128 MiB`) | `RaysHouseSurface (64 B)`: `126.56 MiB` @ 1080p (`98.9%`!) / `506.25 MiB` @ 4K (`3.96×` OVER); `DenoiserPixelInput (48 B)`: `94.92 MiB` @ 1080p / `379.69 MiB` @ 4K | Calculated from struct sizes |

### Already Fixed / Killed in `GRAVEYARD.md` & Wave 7 (DO NOT Re-Report)
- Double-counted `ambient_fill * hemi` in `WGSL_SOMA_FUSED_PACK_EVAL_APPLY` — **FIXED** (Wave 7, `-32.6%` MAE).
- Hardcoded `GpuPathTriangle.material_params[2] = 0.0` killing caustics — **FIXED** (Wave 7, `5,948` hits).
- `if (tid == 0u)` serialized Phase 1 hash update in `haar_nrc` — **FIXED** (64-thread parallel collision-owner reduction; note `haar_nrc` itself still dispatches `(1,1,1)` workgroup!).
- Naïve Teschner XOR hash, L2-mean Kaczmarz with `median4`, 16-entry CWBVH8 stack, hero-lane-only 4-wavelength branch PDF, RGBA8 pseudo-AgX, bare point-hash `16 KiB` HRR lobe (`Exp A`, killed `2026-12-24`) — **ALL CLOSED/KILLED**.
- `rh_soma_fused_pass` `wg_has_geo` sky-only early-out before `4096u` SRAM load — **ALREADY PRESENT** (`pipeline.rs:730–754`).
- `rh_turbo_pt_pass` indirect worklist compaction when `soma_hologram_enabled` — **ALREADY WIRED** (`pipeline.rs:8769–8795`).
- `rh_frame_encoder` fusing prep → M1/M2 → M3 → denoise → resolve → soma → turbo → volumetrics → blit(`!use_sr`) inside one encoder — **ALREADY DONE** (`pipeline.rs:6154–6525`).
- Compact `PackedPrevSurface16` (`16 B/px`) & `PackedBounceHit32` (`32 B/px`) — **ALREADY USED** (`pipeline.rs:222, 238, 2245`).

---

## 2. Wiring-Gate Invariants to Preserve (`scripts/check_rayshouse_wiring.py`)

Any optimization **must preserve** these strict checks:
1. All 21 `rays_house/*.rs` modules remain imported/referenced (`0` `ISLAND`s).
2. Zero counter-only toggles (`if self.<flag> { self.<counter> += 1; }`).
3. Zero `#[allow(dead_code)]`, `todo!(`, `unimplemented!(`, `unsafe `, or discarded `let _ = ...ensure_bind_group(` (note: `pipeline.rs` currently discards `let _ = ...ensure_buffer_bind_group` / `ensure_bind_group_with`, which the regex doesn't match, though returning/consuming cleanly is better).
4. **Soma-Honesty:** `execute_soma_hologram_pass` must upload `self.soma_multi_res_grid.words` and **never** `self.soma_lobe.words`; `WGSL_SOMA_FUSED_PACK_EVAL_APPLY` must keep `var<workgroup> wg_has_geo` → `atomicOr` → `atomicLoad` strictly before the `< 4096u` SRAM load loop.
5. `128 MiB` max single storage binding limit (`MAX_SAFE_STORAGE_BINDING_BYTES`).

---

## 3. Brutal Frame-Call X-Ray (Exact `file:line` Citations)

> **Key reality gap:** `VALUE_LEDGER.md` cites "`queue.submit()=2` (`1` runtime `!use_sr`)", which is **only** the textual count inside `execute_pre_tonemap` measured by `check_rayshouse_wiring.py:424–426`. Across a real unified frame (`unified_pipeline.rs` + `rays_house` + `ForeplaySR`), the GPU actually sees **7–10 `queue.submit()` calls and 5–6 unconditional synchronous `pollster::block_on(scope.pop())` stalls even in `--release` builds**.

### F1. 5–6 Unconditional Synchronous `push_error_scope` + `pollster::block_on` Stalls Per Frame (`--release`!) — **CRITICAL**
- **Sites:**
  - `crates/foreplay-render/src/unified_pipeline.rs:4559, 4770–4771` (`encoder`)
  - `crates/foreplay-render/src/unified_pipeline.rs:5204, 5269–5270` (`light_enc`)
  - `crates/foreplay-render/src/unified_pipeline.rs:5555, 5664–5665` (`ov_enc`)
  - `crates/foreplay-render/src/unified_pipeline.rs:6079, 6108–6109` (`ray_enc`)
  - `crates/foreplay-render/src/unified_pipeline.rs:6314, 6593–6594` (`tm_enc`)
  - `crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs:2150–2167` (`bridge_to_rayshouse_surfaces_resident` — unconditional `push_error_scope` + `block_on`!)
  - *(Note: `pipeline.rs:6159, 6527` properly gates its error scope behind `cfg!(debug_assertions)` — still stalls every dev/debug frame, e.g. `fernbank_island --rt-verify`.)*
- **Why it kills us:** Every `scope.pop()` awaited via `pollster::block_on` drains/synchronizes the GPU driver validation queue mid-frame, destroying CPU/GPU pipelining and turning async Metal/Vulkan command buffers into 5–6 serial stop-and-go bubbles **every single frame in release builds**.
- **(A) Caller-Side Fix:** Gate all 6 scopes on `cfg!(debug_assertions)` (or a `debug_validation: bool` opt-in flag used only in tests/CI).
- **(B) Engine-Call Contract Mod:** Replace per-pass `push_error_scope` + `block_on` with a single **frame-level async validation ring** (or `wgpu::Device::on_uncaptured_error` callback + frame fence) and return `Result<(), RenderHardwareError>` without stalling the render thread.

### F2. True `queue.submit()` Count Is 7–10/Frame (Hidden Outside `execute_pre_tonemap`'s AST Check) — **CRITICAL**
- **Sites:**
  - `unified_pipeline.rs:4770, 5269, 5664, 6108, 6593` (**5 submits**)
  - `rays_house/pipeline.rs:6525` (main `rh_frame_encoder`), `6601` (SR blit encoder when `use_sr`)
  - `rays_house/pipeline.rs:6998` (`sync_ray_query_as` — own encoder + submit on *any* `versions` change!)
  - `rays_house/pipeline.rs:7209` (`build_light_tree_gpu` — own encoder + submit on *any* `light_version` change!)
  - `gpu_visbuf_3dgs_sr.rs:4712` (`upscale_resident_impl` — own `foreplay_sr_resident_encoder` + submit + 2 separate compute passes `sr_taau_pass` & `sr_rcas_pass`!)
  - `gpu_visbuf_3dgs_sr.rs:2042, 2162` (VisBuf raster + VisBuf→RaysHouse bridge in 2 separate submits!)
  - `fluid_flux_exact_gpu.rs:1594` (`step` submits separately per fluid call)
- **Why it kills us:** Each `queue.submit()` incurs Metal/Vulkan kernel/driver submission overhead, flushes command buffer scheduling, and prevents cross-pass hazard folding & tile-memory retention (Apple M5 TBDR). Worse, `check_rayshouse_wiring.py:424–426` only counts textual `queue.submit(` inside `execute_pre_tonemap` and `execute_turbo_pt_pass`, giving a **false green `1–2`**.
- **(A) Caller-Side Fix:** Thread `&mut wgpu::CommandEncoder` into `build_light_tree_gpu`, `sync_ray_query_as`, `ForeplaySrUpscaler::upscale_resident_buffers_with_reactive`, and `blit_final` (`use_sr` path), cutting `rays_house` from **3–5 → 1 submit** even with SR + dynamic lights + moving objects.
- **(B) Engine-Call Contract Mod:** Change `RayPipeline::execute_pre_tonemap`, `ForeplaySrUpscaler::encode_upscale`, `GpuVisBufPipeline::encode_visbuf`, `FluidFluxExactGpu::encode_step`, and `unified_pipeline` stages to take a shared **`&mut FrameEncoder<'_>`** (deferred `queue.write_buffer` staging ring uploaded once before the single end-of-frame `queue.submit()`), collapsing **7–10 → 1 submit/frame**!

### F3. Scene Sync Re-Hashes Every Vertex/Index & Does O(N²) Scans + Dead `soma_lobe` Bake + Full 368k-Tri TurboPT Rebuild on ANY Change — **CRITICAL**
- **Sites:**
  - `rays_house/pipeline.rs:4999–5009` & `5131–5136`: Byte-by-byte scalar FNV-1a over **every vertex position (`3 × f32`) and index** of every `draw_item` and `multimesh` **every single frame**.
  - `rays_house/pipeline.rs:5063–5066` & `5109`: `self.draw_instance_ids.iter().find(...)` and `!desired_instances.iter().any(...)` — **two O(N²) linear scans** per frame.
  - `rays_house/pipeline.rs:5068`: `self.contract.instance(inst_id).cloned()` per draw item per frame.
  - `rays_house/pipeline.rs:4976, 5117, 5152, 5241, 5286`: 6 fresh `Vec::with_capacity(...)` allocs/drops per frame + `causal_matsynth.combustion_lights()` (`causal_matsynth.rs:2416`) allocates a fresh `Vec<RaysHouseLight>` every frame.
  - `rays_house/pipeline.rs:5501–5505`: iterates `self.contract.meshes().values()` every frame to recompute `last_dgf_cluster_count` even when `versions == last_synced_versions`.
  - `rays_house/pipeline.rs:8184–8327` (`execute_soma_hologram_pass`): triggers full CPU `ShadowHandbookTable` + `MultiResHoloGrid16K` bake + `handbook.occluders.clone()` on `self.soma_synced_versions != versions` (**any** single material/transform/light tweak!). **Even worse (`L8290–8310`):** it ALSO bakes `HolographicEgmLobe16KPackedF16::pack_from_samples(...)` into `self.soma_lobe` — **pure dead CPU work**, because `self.soma_lobe.words` is **never uploaded to GPU** (only `self.soma_multi_res_grid.words` is uploaded at `L8315`!).
  - `rays_house/pipeline.rs:8511–8682` (`execute_turbo_pt_pass`): triggers on `self.turbo_synced_versions != versions` (**any** single light flicker, material edit, or moving prop transform!), reallocates `world_tris: Vec<GpuPathTriangle>` (`367,883 × 144 B = 50.52 MiB` for Fernbank!), transforms every vertex & inverse-transpose normal on CPU, runs `build_turbo_bvh2` on CPU, and re-uploads **~70+ MiB** (tris + BVH2) to GPU!
  - `rays_house/pipeline.rs:5938–5964`: allocates `Vec<GpuSdfOccluder>` and calls `pool.write_slice("rh_sdf_occluders", ...)` unconditionally **every frame** when `gi_active && !input.occluders.is_empty()`.
- **(A) Caller-Side Fix:** Delete the dead `self.soma_lobe` bake inside `execute_soma_hologram_pass` (`L8290–8299`), gate `last_dgf_cluster_count` on `versions != last_synced_versions`, replace `draw_instance_ids` Vec scans with a persistent `HashMap<u64, InstanceId>` + reusable scratch `Vec`s, split `turbo_synced_versions` into `struct_version` (BLAS/BVH2) vs `light_version` (light CDF only!) vs `material_version` (material patch!), and gate `rh_sdf_occluders` upload on occluder dirty hash.
- **(B) Engine-Call Contract Mod:** Add `mesh_handle: u64` + `version: u64` (immutable geometry ID + monotonic revision) to `HardwareDrawItem3D` so `sync_scene_from_unified` is **O(1) per item** (zero vertex re-hashing!). Replace `TurboPT`'s flattened world-space `Vec<GpuPathTriangle>` with the **already-built two-level `rh_instances` + `rh_raw_tris` + `rh_cwbvh_nodes` TLAS/BLAS** (zero duplicate 50.5 MiB scene copy, zero CPU BVH2 rebuild on transform changes!).

### F4. 20+ Fragmented Compute-Pass Scopes & Heavy Redundant Full-Res Memory Traffic (`pipeline.rs`) — **HIGH**
- **Sites:** `rays_house/pipeline.rs:6163–6524` emits **~20 separate `enc.begin_compute_pass(...)` blocks** inside `rh_frame_encoder` (plus `build_light_tree_gpu` at `L7195–7207` opens `log2(N)` separate compute passes — **10 passes for 1,024 lights!** — and `causal_matsynth.rs:2652, 2688, 2718, 2727` adds 4 more!). Each `begin_compute_pass` drop ends the Metal/Vulkan compute encoder and forces a barrier/flush boundary.
- **Worst full-res redundant passes (1080p = `2.07 Mpx`; `RaysHouseSurface = 126.56 MiB`):**
  1. **`rh_prep_guide_pass` (`pipeline.rs:1586–1634`):** Fires a **full-res primary ray (`trace_primary_tag`, 2.07M rays/frame!)** purely to recover `inst_flags` & `inst_id` missing from upstream `full_surf`!
  2. **`rh_guide_pass` (`pipeline.rs:1636–1667`):** Reads `64 B/px` `trace_surf` (`126.6 MiB`), writes `32 B/px` `DenoiserGuideAux` (`63.3 MiB`) = **`189.8 MiB`/frame** for 10 lines of ALU (`albedo*(1-m)` + Schlick Fresnel)!
  3. **`rh_nrc_prep` (`pipeline.rs:2266–2280`):** Standalone pass copying `pos_depth` + `normal_roughness` (`32 B/px`) out of `trace_surf` into `nrc_queries` (`rh_scratch_b`) = **`189.8 MiB`/frame** of pure `memcpy`!
  4. **`rh_pack_prev_surf` (`pipeline.rs:2245–2264`):** Standalone pass reading `126.6 MiB` `trace_surf` just to write 3 packed fields (`16 B/px` = `31.6 MiB`).
  5. **`rh_resolve_trace_hdr` → `rh_blit_final` (`pipeline.rs:2366–2426`):** `resolve` writes `31.6 MiB` `trace_hdr`, `blit` immediately re-reads `31.6 MiB` `trace_hdr` and writes **both** `31.6 MiB` `full_hdr_stor` and `15.8 MiB` `final_hdr_tex` (`Rgba16Float`) — **`110.7 MiB`!**
  6. **`rh_m2_init` → `rh_m2_vis` (`pipeline.rs:1745–1952, 6208–6235`):** Back-to-back per-pixel dispatches (no spatial dep between them!) round-tripping `126.6 MiB` `trace_surf` + `31.6 MiB` reservoir.
  7. **`rh_soma_fused_pass` (`pipeline.rs:714–915`):** Serial **16-pixel-per-thread** loop inside `@workgroup_size(64,1,1)` with `16 KiB` `var<workgroup> wg_grid` (low occupancy; a single geometry pixel in a 1024-px tile forces loading all `4,096 × u32`). Per pixel it does 3 uncached `64 B` surface reads (`192 B/px` for finite-diff grad), **~100+ hash/f16 shared-mem lookups**, and a linear `0..occ_count` (up to 64) OBB ray-slab loop (`L867–872`) with zero BVH or workgroup culling.
  8. **`rh_m3_haar_nrc_pass` (`pipeline.rs:6308` & `haar_nrc.rs:1107`):** Still dispatches **`dispatch_workgroups(1, 1, 1)`** (single-workgroup serial training bottleneck!) even though `soma_had8_nrc` (`dispatch(8,1,1)`, `3,552 B` shmem) already passed Wave 7 parity.
- **(A) Caller-Side Fix:** Put back-to-back independent/chained dispatches inside the same `ComputePass` (e.g., `light_levels` with explicit subgroup/memory barriers or fused 3-level tree reductions); eliminate `rh_nrc_prep` by reading `trace_surf` directly in `nrc_infer`; fuse `rh_guide_pass` ALU into `M2_SPATIAL`/`DENOISER`; fuse `rh_pack_prev_surf` into `rh_resolve_trace_hdr` (or `rh_m2_spatial`); fuse `rh_m2_init + rh_m2_vis`; fuse `rh_resolve + rh_blit_final` when `!use_sr && !soma && !turbo && !volumetrics`.
- **(B) Engine-Call Contract Mod:** Carry `(inst_flags, inst_id)` directly inside the G-buffer/VisBuffer pack (`unified_pack_rays_house_surface` / `bridge_to_rayshouse_surfaces_resident`), **deleting `2.07M` primary RT rays/frame**! Switch `pipeline.rs` from `AoS 64 B RaysHouseSurface` to split **SoA (`PackedSurface16` depth/octN/id + `Material16` albedo/rough/metal + `Pos12` or reconstructed-from-depth)** — slashing 4K max binding from **`506 MiB` → `<= 64 MiB`** and halving memory bandwidth across every pass.

### F5. Dead Per-Frame Work: Unbound `PersistentBindTable` Sync + `BTreeMap<&'static str>` Lookups Every Pass — **HIGH**
- **Sites:**
  - `rays_house/pipeline.rs:6007` → `8021–8107` (`sync_persistent_handle_table`): Every single frame, hashes 4 slot buffer generations, calls `ensure_storage("rh_ht_table")`, `ensure_buffer("rh_ht_frame_ids")`, `handle_table.ensure_bind_group(...)`, and caches `self.ht_cached_bg`. **Repo-wide `rg` proves `ht_cached_bg` / `handle_table_bind_group()` is NEVER bound in ANY render or compute pass anywhere in `crates/`** (only asserted `is_some()` in unit tests at `pipeline.rs:11212, 11261`)!
  - `gpu_scratch.rs:1108–1114, 1358–1393`: `GpuBufferPool` uses **3 `BTreeMap<&'static str, ...>`** (pointer/byte string comparison tree walks!). `execute_pre_tonemap` calls `ensure_storage` (16×), `generation_hash` (15+×), `ensure_buffer_bind_group` / `ensure_bind_group_with` (20+×), and `bind_group(...)` (20+×) **every frame** = **~150+ `BTreeMap<&str>` traversals/frame**. (And on any cache miss, `ensure_buffer_bind_group` allocates a `Vec<&wgpu::Buffer>` at `gpu_scratch.rs:1391`.)
  - `rays_house/pipeline.rs:5936–5980`: `rc_ext_bg_key` & `cs_ext_bg_key` + `ensure_buffer_bind_group` called unconditionally every frame for `rh_soma_fused`, `rh_den_fused`, `rh_splat_direct`, `rh_splat_bounce`.
- **(A) Caller-Side Fix:** Skip `sync_persistent_handle_table` overhead when unchanged (already cheap at ~250 ns, except `BTreeMap` lookups); better: **actually bind `ht_cached_bg` at `@group(1)`** to replace 20+ per-pass `ensure_bind_group_with` checks!
- **(B) Engine-Call Contract Mod:** Replace `BTreeMap<&'static str, ...>` in `GpuBufferPool` with a typed **`SlotId(u16)` dense `Vec`** (compile-time enum indices, `O(1)` array indexing, 0 string compare, 0 `Vec` alloc) + a **single persistent `@group(1)` resource table** (matching our `BASELINE.md` `250 ns/frame` `PersistentBindTable`!) so frame passes only pass dynamic offsets / push-constants (immediate bytes).

### F6. Redundant `16.6–66.4 MiB` `copy_texture_to_buffer` & Unconditional Geometry/MLP Uploads (`gpu_visbuf_3dgs_sr.rs`) — **HIGH**
- **Sites:**
  - `gpu_visbuf_3dgs_sr.rs:1726–1790`: `render_visbuf_resident` calls `self.pool.write_slice(...)` **every single frame** on `visbuf_meshlets`, `visbuf_vertices`, `visbuf_indices`, `visbuf_instances`, AND **`visbuf_fntc_mlp`** (static neural weights!).
  - `gpu_visbuf_3dgs_sr.rs:2009–2029`: Executes full-screen `encoder.copy_texture_to_buffer(visbuf_rg32uint → visbuf_texels_storage)` **every frame** (`15.8 MiB` @ 1080p, `63.3 MiB` @ 4K, **plus row-padding waste**) solely so compute resolve (`pass2_resolve_visbuffer_pbr`) and bridge (`cs_visbuf_to_rayshouse_surface`) can read a `storage` buffer instead of `texture_2d<u32>` via `textureLoad`!
  - `gpu_visbuf_3dgs_sr.rs:2039` vs `2160`: `render_visbuf_resident` & `bridge_to_rayshouse_surfaces_resident` are separate `queue.submit()` calls (`2042` & `2162`), and `bridge` ends in an unconditional `pollster::block_on(scope.pop())` (`2165`).
  - `gpu_visbuf_3dgs_sr.rs:3566–3680` (`composite_3dgs_over_visbuffer_gpu`): allocates fresh BGL, 6 GPU buffers, and bind group on **every call**.
- **(A) Caller-Side Fix:** Add `dirty_versions` guards so static `vertices`/`indices`/`meshlets`/`fntc_mlp` upload only on change; pool buffers/BGL/BG in `composite_3dgs_over_visbuffer_gpu`; gate `scope.pop()` on `cfg!(debug_assertions)`.
- **(B) Engine-Call Contract Mod:** Change `WGSL_VISBUF_RESOLVE` and `WGSL_VISBUF_TO_RAYSHOUSE_SURFACE` to bind **`texture_2d<u32>` (`visbuf_rg32uint`)** directly (`textureLoad`), **eliminating `visbuf_texels_storage` (`15.8–63.3 MiB` VRAM) AND the full-screen `copy_texture_to_buffer` DMA copy**! Better yet, fuse VisBuffer resolve + `RaysHouseSurface` emit into one single compute pass reading the `Rg32Uint` texture once.

### F7. `fernbank_island` Dual-Path Duplication & Per-Frame Sorting / Allocation (`fernbank_island.rs`, `renderer.rs`, `rt_proving_ground.rs`) — **MEDIUM-HIGH**
- **Sites:**
  - `fernbank_island.rs:845–861`: When Rays House is toggled ON (`[KeyR]`), the window loop runs **`renderer.render_frame(...)` (full raster + 2048² shadow pass + wet-lens + egui HUD)** AND THEN **`self.rays_runner.step_frame(...)` at `320×180`** on a **completely separate `WgpuRenderDevice`** (`rt_proving_ground.rs:290–292`) whose output isn't even composited onto the window surface (only updates the window title bar stats at `fernbank_island.rs:866`!).
  - `fernbank_island/renderer.rs:1590–1602`: Allocates and sorts a fresh `Vec<(usize, usize)>` every frame in `prepare_frame_buffers` to batch dynamic instances (even when `instances` count/order is static), then `write_buffer` uploads the entire `instance_staging`.
  - `fernbank_island/rt_proving_ground.rs:308–317`: Clones `self.cached_world_items`, allocates + sorts `Vec<(f32, &DynamicInstance)>`, constructs up to 16 `HardwareDrawItem3D::new_cube(...)` meshes (allocating vertex/index `Vec`s per cube!) **every frame**, and allocates `draw_item_extras` (`L356–365`).
  - `fernbank_island/renderer.rs:1286–1288`: Allocates `extra_cmds = Vec::new()` and `textures_to_free = Vec::new()` every frame; `1363–1400` (`render_to_png`) creates unpooled offscreen texture + readback buffer per capture.
  - `fernbank_island/renderer.rs:1749–1880`: `encode_world_pass` runs `2048×2048` shadow pass (`encode_shadow_pass`), opaque world, optional `shore_optics` copy+composite pass, translucent, optional wet-lens pass, and HUD pass — all good in 1 submit (`1438`), except shadow map re-renders static world every frame even when sun/camera/casters haven't moved!
- **(A) Caller-Side Fix:** Reuse `sorted: Vec<(usize, usize)>` inside `IslandRenderer`, reuse `draw_items` & pre-built unit cube mesh in `InteractiveRaysRunner`, and skip static shadow-map redraw when sun+camera anchor unchanged (dirty flag).
- **(B) Engine-Call Contract Mod:** Unify `InteractiveRaysRunner` onto `IslandRenderer`'s `wgpu::Device`/`Queue` (zero duplicate device/context/VRAM) and composite its HDR output onto the surface (or disable `rays_runner` raster shadow duplication when RT shadows are active).

### F8. Standalone / Prototype Frame Paths That Reallocate Everything Per Call (Must NOT Be Wired As-Is!) — **MEDIUM**
- **`rays_house/denoiser.rs:3338–3690` (`ForeplayDenoiser::denoise_frame` → `dispatch_wgpu`):** Creates **14 GPU buffers, 2 shader modules, 2 compute pipelines, 2 bind groups, and 4 synchronous `wait_indefinitely` readbacks every single call!** (Resident path in `pipeline.rs` avoids this — keep `denoise_frame` strictly marked test/offline only.)
- **`nanite_compressed_visbuf.rs:2687–2945` (`execute_with_hw_consumer`):** Creates **16 GPU buffers, 2 bind groups, and 5 staging readback buffers** on every call.
- **`visbuf_pipeline.rs:230–390` (`OneDrawVisBufPipeline::execute_one_draw_frame`):** CPU prototype: clones every `Meshlet` into `scratch_dag.nodes` with `children: Vec::new()` (`L232–245`), rebuilds `HiZPyramid` **twice** per frame (`L272`, `L342` allocating inner `Vec`s), allocates `Vec<SatinStageDispatch>` (`L367`), and rasterizes/shades pixel-by-pixel on CPU.
- **`tessera.rs:1999–2081` (`TesseraClusterPipeline::execute_frame_plan`):** Orchestrates purely CPU stubs (`cull_nanite_two_pass_cpu`, `cull_vsm_dirty_clusters_cpu`, `skin_nanite_clusters_cpu`, `evaluate_workgraph_cpu`) — zero GPU encoder/command dispatch wired yet.
- **`fluid_flux_exact_gpu.rs:1572–1595` (`step`):** Clean pre-allocated ping-pong buffers & bind groups, **good template**, though emits `3 * iterations + 1` separate `begin_compute_pass` scopes and its own `queue.submit()` instead of taking `&mut CommandEncoder` / fusing `integrate_height + apply_modifiers`!
- **`rays_house/backend.rs:3996, 5047, 5206, 5356`:** Standalone ray-query/cwbvh8 backend trait methods each create an encoder, submit, and synchronously read back (`readback_buffer_vec`). Fine for proving-ground/tests; keep off the live frame loop.

---

## 4. Ranked Top 8 Wild Bets / Moonshot Optimizations

| Rank | Wild Bet | Target Seam (`file:line`) | Impact (Measured → Projected) | Effort | Standalone Falsification Micro-Benchmark + Kill Criterion |
|---:|---|---|---|---|---|
| **1** | **Single-Submit `FrameEncoder` + Zero Release Validation Stalls** | `unified_pipeline.rs:4559–6594`, `pipeline.rs:6525,6601,6998,7209`, `gpu_visbuf_3dgs_sr.rs:2150,4712` | **`7–10 submits + 5–6 block_on stalls` → `1 submit + 0 stalls/frame`** (proj. **`2–5×` lower CPU frame time & latency**, huge M5 TBDR/NVK win) | **Low–Med** (1–2 days) | Run 200 steady-state `1080p` frames on M5 (`--release`) comparing current vs `cfg!(debug_assertions)` scopes + single `CommandEncoder`. **Kill** if p50 wall time improves `< 15%`. |
| **2** | **Delete `2.07M` Redundant Primary Rays + SoA `16 B/px` Surface Split** | `pipeline.rs:1586–1634, 4336–4400`, `unified_pipeline.rs:6085` | Eliminates **`2.07M` BVH/RQ rays/frame**; drops `RaysHouseSurface` from **`126.6 → 31.6 MiB` @ 1080p (`506 → 126 MiB` @ 4K, unlocking native 4K!)**; enables **`ProcrustesDeltaTile44` (`43.5 MiB` @ 4K)** | **Med** (2–4 days) | Pack `(inst_flags, inst_id)` in VisBuf/G-buffer pack shader; measure `rh_prep` GPU timestamp before/after at 1080p & 4K. **Kill** if `rh_prep` drops `< 40%` or 4K max binding stays `> 128 MiB`. |
| **3** | **Two-Level TurboPT Reuse + Kill Dead `soma_lobe` Bake + O(1) Dirty-ID Sync** | `pipeline.rs:4999–5115, 8290–8310, 8511–8682` | On dynamic frames (1 moving prop / flickering light): **`~50–70 MiB` CPU rebuild+upload (`~15–40 ms` stall) → `< 4 KiB` transform/light patch (`< 0.05 ms`)**; **`O(N²) → O(N)`** scene sync; deletes `100%` dead `soma_lobe` CPU bake | **Med** (2–3 days) | Bench 100 frames on Fernbank (`367,883` tris) moving 1 prop per frame + toggling 1 light energy. **Kill** if per-frame CPU sync+TurboPT prep stays `> 0.5 ms` p99. |
| **4** | **Mega-Pass Fusion (`guide` + `nrc_prep` + `pack_prev` + `m2_init/vis` + `resolve+blit` + `light_tree`)** | `pipeline.rs:1636, 1745–1952, 2245–2280, 2366–2426, 7195–7207` | Cuts **`~20 → ~7` compute passes** (and `light_tree` **`10 → 2` passes**); eliminates **`~650–800 MiB/frame`** of redundant 1080p VRAM read/write traffic (4× at 4K!) | **Med** (2–3 days) | GPU timestamp delta on M5 across `rh_frame_encoder` at 1080p (`use_sr=false`). **Kill** if total GPU time improves `< 12%` or `HDR MAE` regresses `> 0.0005`. |
| **5** | **Direct `texture_2d<u32>` VisBuffer Bind (Delete `copy_texture_to_buffer`)** | `gpu_visbuf_3dgs_sr.rs:2009–2029, 2059–2167` | Deletes **`15.8 MiB` @ 1080p / `63.3 MiB` @ 4K** VRAM buffer + full-screen texture→buffer copy every frame; fuses VisBuf resolve + RaysHouse emit into **1 pass** | **Low** (0.5–1 day) | Compare M5 GPU timestamp + VRAM peak for `render_visbuf_resident + bridge` at `1920×1080` and `3840×2160`. **Kill** if `textureLoad` resolve is slower than buffer read on M5/NVK. |
| **6** | **Swap `haar_nrc` `(1,1,1)` → `soma_had8_nrc` `(8,1,1)` + Live `ProcrustesDeltaTile44` & `LoopedCfg`** | `pipeline.rs:6233/6308, 4643–4697`, `haar_nrc.rs:1107` | Replaces **1-workgroup serial stall (`14,872 B` shmem)** with **`8`-WG `0`-mul 1-bit sign basis (`3,552 B` shmem, `4.19×` smaller)**; cuts `TemporalMemory8Ch` **`32 → 5.5 B/px` (`5.82×` VRAM cut)** | **Med** (2–3 days) | Run 60-frame M5 A/B (`enable_haar_nrc=true`) measuring NRC pass ms, temporal memory bytes, and `HDR MAE`/`PSNR`. **Kill** if train speedup `< 2.0×` or RMSE `> 1.15×` `haar_nrc`. |
| **7** | **Workgroup-Level `Soma` Refactor: `8×8` Tile + Shared Halo + Occluder Bitmask/BVH** | `pipeline.rs:714–915` | Fixes **16-px/thread serial loop** & `16 KiB` shmem low-occupancy trap; cuts `192 B/px` finite-diff surface reads (`3× → 1×` via shmem halo) + replaces `O(64)` linear OBB scan with 1 WG-culled bitmask/BVH (`~3–6×` faster `rh_soma_fused_pass`) | **Med–High** (3–4 days) | Standalone compute shader bench on 1080p Fernbank G-buffer (varying sky% 0/50/90% and `occ_count` 16/64). **Kill** if median `rh_soma_fused_pass` speedup `< 1.8×` or `.handbook` clamp mismatch `> 0` pixels. |
| **8** | **Typed `SlotId(u16)` Buffer Pool + Actually Bind Persistent `@group(1)` Table** | `gpu_scratch.rs:1108–1420`, `pipeline.rs:6007, 8021–8107` | Replaces **~150+ `BTreeMap<&'static str>` walks/frame** + 20 per-pass bind-group checks with **`O(1)` dense indexing + 1 `250 ns/frame` root table** (`0` steady-state BG rebuilds, zero unbound dead sync!) | **Med** (2 days) | CPU micro-bench (`black_box`, 10,000 frames) comparing `BTreeMap<&str>` pool dispatch prep vs `SlotId` dense array + single `@group(1)`. **Kill** if CPU prep saves `< 15 µs/frame` (only worth doing for cleanliness/scale if `< 15 µs`). |

---

## 5. Recommended First Execution Sequence
1. **Immediate Kintsugi (`0.5–1 day`):** Bet **#1** (`cfg!(debug_assertions)` on all 6 error scopes + true `queue.submit()` counter in `check_rayshouse_wiring.py`) + dead `soma_lobe` bake deletion (part of **#3**) + Bet **#5** (direct `texture_2d<u32>` VisBuf bind).
2. **Wave 8 Throughput Unlock (`3–5 days`):** Bet **#2** (pass `inst_flags`/`inst_id` from raster/VisBuf + SoA 16 B/px split for native 4K!) + Bet **#3** (two-level TurboPT reuse + `HashMap` scene sync) + Bet **#4** (mega-pass fusion).
3. **Wave 8 Soma-v2 Live Activation (`3–4 days`):** Bet **#6** (`soma_had8_nrc` `(8,1,1)` + `ProcrustesDeltaTile44` live swap) + Bet **#7** (`rh_soma_fused` occupancy/halo/occluder refactor) + Bet **#8** (`SlotId` pool + bind `@group(1)`).
