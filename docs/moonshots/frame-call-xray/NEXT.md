# What is left of `frame-call-xray`

The first wave is in: physics areas, simulation, face rigs, editor lists and GPU buffers. Line numbers below are from the older tree Gemini scanned; run `python3 scripts/frame_call_xray.py` for today's. Two gates still need a real machine: Rapier with and without `enhanced-determinism` (worth it from 1.35 times faster), and the timings of the ignored `bench_` tests in release.

## 2. Deferred `NEXT_WAVE` Items (Blocked Only by Concurrent Dirty WIP Files)
- `crates/foreplay-render/src/rays_house/pipeline.rs`: Delete dead `soma_lobe` CPU bake (`L8290` / `L9247`), bind `ht_cached_bg` at `@group(1)`, swap `haar_nrc` `(1,1,1)` → `soma_had8_nrc` `(8,1,1)`, two-level `TurboPT` reuse, eliminate `rh_prep` 2.07M redundant primary rays, split `RaysHouseSurface` (`64 → 16 B/px` SoA), coalesce passes (`~15–18 → 1–3`).
- `crates/foreplay-render/src/unified_pipeline.rs`: Collapse 5–7 `queue.submit()` → 1 `FrameEncoder`, coalesce `30` `write_*` calls into 1 `FrameUploadArena`, sort G-buffer draws by material BG, gate `push_error_scope` behind `cfg!(debug_assertions)`.
- `crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs`: Bind `visbuf_rg32uint` directly as `texture_2d<u32>` (delete `15.8–63.3 MiB` `copy_texture_to_buffer`).
- `Cargo.toml:58-59`: Move `rapier` `enhanced-determinism` behind opt-in `lockstep-det` feature (enable `simd8` + deterministic `parallel` for local spaces — **gated by `S3b` probe >= 1.35×**!).
- `Cargo.toml:43`: Consider gating `bevy_reflect` behind an editor/scripting feature (used in only 3 files).
- `crates/foreplay-editor/src/{lib.rs, tabs/viewport_3d.rs}`: Eliminate 4 `egui_input_clone` sites (`lib.rs:1149`, `atlas.rs:95`, `viewport_3d.rs:1321`, `worldcraft/mod.rs:182`) and extend native `TextureId` present to `TesseraVisBufGpuDriven` & `draw_pbr_agx_viewport`.
- `crates/foreplay-player/src/persona_runtime.rs`: Cache `SkinOpticsVertex` on `PersonaResidentSlot` (eliminate clean-frame CPU per-vertex `sin`/`cos` + 3 `Vec` allocs).

## 3. 150% Ideas Discovered During Wave 1
1. **`SimDirectRunner` (`foreplay-sim`):** Pre-initialized `SystemState`s bypassing `Schedule::run` + per-system `catch_unwind` (~55% of blank-world cost in `causal_ecs`!).
2. **`Has<DirtyInventory>` spread:** Apply S2's guard to `crafting.rs:314,348,387`, `building.rs:306`, and `world_interaction.rs:307,473-474`.
3. **`PhysicsServer3D` lazy sync:** Make `sync_rapier_to_world_state` dirty-gated once `PhysicsServer3D` stops reading `world_state` directly.
4. **CI Ratchet:** Wire `python3 scripts/frame_call_xray.py --baseline docs/amok/frame-call-xray/assets/xray_baseline.json --fail-on-regression` into pre-merge checks.
5. **Pre-existing rename UX bug noted by `GAP_AUDITOR`:** `hierarchy.rs:264-275` resets `rename_buf` to `target_node.name` every frame (out of S5 scope).

## 4. Upstream Substrate PR / Bypass Candidates (`TRUE_LONG_POLE`)
- **`wgpu-core 30.0.2`:** Elide empty `(wgpu internal) Pre Pass` `MTLCommandBuffer` splits on Metal (`compute.rs:924-953`, `render.rs:2725-2765`); add staging ring to `PendingWrites` (`resource.rs:1264-1287`).
- **`wgpu-hal 30.0.2` Metal:** `MTLHeap` + `HazardTrackingModeUntracked` + `useHeap:`, dirty-checked raster state, `Arc<PipelineStageInfo>` (no `MTLLibrary` retain/release per switch).
- **`bevy_ecs 0.20.1`:** `try_resource_scope` (`world/mod.rs:2894-2909`) currently calls `EntityWorldMut::take` + `flush()`; in-place scoped borrow avoids archetype churn.
- **`parry3d 0.31.1`:** Split `deterministic-order` (`IndexMap`) from `cross-isa-math` (`libm_force` + `scalar-math`).
- **`egui-wgpu 0.36.2 / 0.37.0`:** Reuse same-size textures on `pos: None`, single VB/IB bind + `first_index`/`base_vertex`, scissor/BG dedup, dirty-skip `write_buffer_with`.
