# Moonshot Blueprint — `frame-call-xray`

> **Method:** "3 Friends on Ultra" — direct source-level X-ray of **both** `fp-engine`'s hottest per-frame call sites **and** the exact upstream source code of `wgpu 30.0.2` / `wgpu-core` / `wgpu-hal` (Metal), `bevy_ecs 0.20.1`, `rapier3d 0.36.1` (`parry3d 0.31.1`), and `egui-wgpu 0.36.2` (`+ 0.37.0` diff) in `~/.cargo/registry/src/`.
>
> **Detailed Scout Reports:**
> - [SCOUT_GPU_WGPU.md](./SCOUT_GPU_WGPU.md) — `wgpu` / `wgpu-core` / `wgpu-hal` (Metal) + `foreplay-render`
> - [SCOUT_ENGINE_FRAME.md](./SCOUT_ENGINE_FRAME.md) — `rays_house` / `fernbank_island` / `unified_pipeline` / `gpu_visbuf_3dgs_sr`
> - [SCOUT_SIM_ECS_PHYSICS.md](./SCOUT_SIM_ECS_PHYSICS.md) — `bevy_ecs` / `rapier3d` / `egui-wgpu` + `foreplay-sim` / `foreplay-physics` / `foreplay-persona` / `foreplay-editor`

---

## Cross-Scout Fact-Check (Zero Myths)

- **Corrected claim (`push_error_scope` / `pop`):** Scout 2 flagged `push_error_scope` + `pollster::block_on(scope.pop())` as a GPU stall. Scout 1 **directly verified** `wgpu-30.0.2/src/backend/wgpu_core.rs:1845-1895`: `pop_error_scope` locks `error_sink`, pops a thread-local `Vec`, and returns `Box::pin(ready(scope.error))`. It is **NOT** a GPU pipeline stall — just avoidable CPU mutex + heap churn in `--release` (still worth gating behind `cfg!(debug_assertions)`).
- **Verified real hidden cost in `rays_house`:** `check_rayshouse_wiring.py:424-426` reports `queue.submit()=2` (`1` runtime `!use_sr`), which counts *only* inside `execute_pre_tonemap`. Across a full unified zero-copy frame, the GPU actually sees **5–7 `queue.submit()` calls** (up to **7–10** when `sync_ray_query_as`, `build_light_tree_gpu`, `ForeplaySR`, or `fluid_flux_exact_gpu` fire), AND each `begin_compute_pass` splits into **2 `MTLCommandBuffer`s** inside `wgpu-core`!
- **Verified `wgpu-types` release behavior:** `InstanceFlags::default()` is `empty()` in `--release`, so `VALIDATION_INDIRECT_CALL` compute shaders are already OFF in release builds.
- **Verified `egui-wgpu-0.37.0`:** Upgrading from `0.36.2` → `0.37.0` fixes **none** of the draw-state dedup, texture-recreation, or per-frame upload issues (it only adds `texture_flag_buffers`).
- **Substrate rule (`AGENTS.md` / `Cargo.toml:42`):** *"Bevy is an upgradable modular substrate, NEVER a fork."* For `bevy_ecs`/`rapier3d`/`egui-wgpu`, prefer caller-side fixes, feature-flag splits, native `fp-engine` fast paths, or upstream PRs over maintaining forks.

---

## The Incumbent Obligation Cracks (Where Every Frame Bleeds)

| Layer | (A) Caller-Side Waste in `fp-engine` | (B) Inside the Engine / Substrate Call Itself |
|---|---|---|
| **GPU Submission (`wgpu` Metal)** | **5–7 `queue.submit()`/frame** + **15–18 `begin_compute_pass` scopes** in `rays_house/pipeline.rs:6160-6525`; `hyper_draw.rs:2058-2085` fires up to **1,024** `write_buffer` calls on spawn spikes; `unified_pipeline.rs` does **30** `write_*`/frame. | `wgpu-core` emits **2 `MTLCommandBuffer`s per pass** (`(wgpu internal) Pre Pass`!) even though Metal `transition_buffers`/`transition_textures` are **empty `{}`** (`metal/command.rs:582-591`). `StagingBuffer::new` calls **`newBufferWithLength_options` every single `write_buffer`** with zero ring pooling (`resource.rs:1264-1287`). Metal `HazardTrackingModeTracked` is left ON everywhere (`metal/device.rs:478,1925`). |
| **Rays House / VisBuf Frame Loop** | `rh_prep` re-traces **2.07M redundant primary rays/frame** (`pipeline.rs:1586-1634`); `soma_lobe` is baked on CPU & **never uploaded** (`L8290`); `turbo_pt` rebuilds **50.52 MiB** world tris + BVH2 on *any* version bump (`L8511-8682`); `ht_cached_bg` synced every frame & **never bound** (`L8021-8107`); `haar_nrc` still dispatches **`(1,1,1)`** (`L6308`); `gpu_visbuf_3dgs_sr.rs:2009-2029` copies `15.8–63.3 MiB` `copy_texture_to_buffer` every frame. | `RaysHouseSurface` AoS `64 B/px` (`506 MiB` @ 4K = `3.96×` over the `128 MiB` binding limit); `GpuBufferPool` uses 3 `BTreeMap<&'static str, _>` (~150+ string tree walks/frame); fragmented `execute_pre_tonemap` contracts force redundant `guide` (`190 MiB`), `nrc_prep` (`190 MiB`), `pack_prev` (`158 MiB`), `resolve+blit` (`111 MiB`) memory round-trips. |
| **Physics (`rapier3d 0.36.1`)** | `RapierSpace3D::step` mutates-then-undoes `gravity_scale`/`damping`/`force` every step, runs `O(B * A)` area scans (`rapier_backend.rs:2235-2283`), recomputes collider mass properties every step, and `RapierBackend3D::step` runs `swap_to_port_faithful` **every step** (`L4321`). | `Cargo.toml:58-59` forces **`enhanced-determinism`** globally → expands to `simba/libm_force` + `glamx/libm` + `glamx/scalar-math` + `indexmap::IndexMap`, **hard-`compile_error!`s `simd8`** (`lib.rs:19-21`), and leaves deterministic `parallel` (`par_chunks(256)`) off! Any body mutation invalidates `ccd_solver`'s fixed-target cache (`substep.rs:390-396`). |
| **ECS (`bevy_ecs 0.20.1`)** | `step_causal_physics_world_system` calls `remove_resource` + `insert_resource` and `world.query()` **every 120 Hz tick** (`causal_ecs.rs:924-1115`); `compute_world_digest` does random `world.get::<T>(e)` lookups; `SimTween` uses linear `String` scans; `DirtyInventory` inserts a tag component triggering structural moves. | `World::remove_resource` calls `EntityWorldMut::take` → **`BundleRemover` archetype move + `world.flush()`** every tick (`world_mut.rs:1279-1326`); `World::query` allocates a fresh `QueryState` (`FixedBitSet`s); `single_threaded` wraps every system, condition, and `apply_deferred` in `catch_unwind`; `bevy_reflect` is globally enabled for 3 files. |
| **Persona & Editor UI (`egui-wgpu 0.36.2`)** | `persona_runtime.rs:423-441` allocates 3 `Vec`s + CPU per-vertex `sin`/`cos` every clean frame; `foreplay-editor` rebuilds theme (`lib.rs:1126`), clones full `InputState` (`L1145`), clones entire `active_scene.nodes` `BTreeMap` with **`O(N^2)` recursion** (`hierarchy.rs:164,264-269`), and uses `ImageDelta::full` on `PBR` & `TesseraVisBufGpuDriven` viewports. | `egui-wgpu::Renderer::render` has **zero state dedup** (re-binds scissor, texture BG, and sliced VB/IB per mesh); `update_texture` destroys & recreates the GPU texture on every `pos: None` full update (`renderer.rs:702-732`) + `format!()` labels; `update_buffers` allocates `Vec`s and calls `write_buffer_with` even on unchanged frames. |

---

## Master Ranked Wild Bets (Top 10 Across All 3 Layers)

Ordered by **expected real-world frame-time/throughput gain ÷ implementation effort**, with concrete `--release` falsification tests & kill criteria before touching production code.

### Tier 1 — Immediate High-ROI Wins (Low–Med Effort, Huge Measurable Payoff)

1. **Single-Submit `FrameEncoder` + Pass Coalescing (`wgpu` Caller + Engine Contract)**
   - Collapse `unified_pipeline` + `rays_house` + `ForeplaySR` from **5–7 `queue.submit()` → 1/frame** and coalesce `~15–18` `begin_compute_pass` scopes into `1–3` passes (so Metal cuts **30–36 `MTLCommandBuffer`s → 2–6** even *before* any HAL bypass). Also gate `push_error_scope` behind `cfg!(debug_assertions)` and fix `check_rayshouse_wiring.py` to count *all* frame submits.
   - **Falsification test:** 1,000 frames at 1080p (`--release`, M5) comparing 5 submits / 16 compute passes vs 1 submit / 1–2 compute passes. **Kill:** `< 15%` CPU+GPU wall-time win.

2. **Delete Dead `soma_lobe` Bake + O(1) Dirty-ID Sync + Two-Level TurboPT Reuse**
   - Delete `self.soma_lobe` CPU pack (`pipeline.rs:8290-8299`, never uploaded!), replace `draw_instance_ids` `O(N^2)` linear scans with persistent `HashMap` + scratch `Vec`s, split `turbo_synced_versions` into `struct`/`light`/`material` (reuse `rh_instances` + `rh_raw_tris` + `rh_cwbvh_nodes` instead of rebuilding 50.52 MiB world tris!).
   - **Falsification test:** 100 Fernbank frames (`367,883` tris) moving 1 prop/frame + flickering 1 light. **Kill:** CPU sync+TurboPT prep stays `> 0.5 ms` p99.

3. **Coalesced `FrameUploadArena` + Fix `hyper_draw.rs` Spawn Storm + `HiZ` BG Cache**
   - Replace `30+` per-frame `queue.write_buffer` calls (`unified_pipeline.rs`, `rays_house`) and up to `1,024` spawn-spike `write_buffer`s (`hyper_draw.rs:2058-2085`) with **1 coalesced staging upload/frame** (or triple-buffered UMA `StorageModeShared` ring — see Bet #8). Pool `d2v_u`/`d2v_bg`/`fade_u`/`fade_bg` and `HiZ` `from_depth_bg`.
   - **Falsification test:** 1,000 frames of 30× 256 B uploads + `hyper_draw` 256-spawn spike comparing stock vs 1 coalesced `write_buffer` vs UMA ring. **Kill:** UMA ring if it beats coalesced single upload by `< 15 µs/frame`.

4. **Kill `foreplay-sim` Per-Tick Archetype Moves + Per-Tick `QueryState::new`**
   - Replace `remove_resource` + `insert_resource` with `world.resource_scope` (`causal_ecs.rs:924-1115`) and cache `QueryState` / `SystemState` (plus dirty bool instead of `commands.entity(e).insert(DirtyInventory)`).
   - **Falsification test:** 10,000 ticks of `populate_rich` (`causal_ecs_alt_schedule_probe.rs`) before/after; verify bit-exact FNV-1a digest. **Kill:** `< 15%` TPS gain.

5. **Decouple Rapier `enhanced-determinism` → Opt-In `lockstep-det` + Enable `simd8` & `parallel` (+ Fix `RapierSpace3D` Area Thrash)**
   - Move `enhanced-determinism` out of unconditional `Cargo.toml:58-59`; enable `simd8` + deterministic `parallel` (`set_thread_pool`) for local spaces; stop mutate-then-undo `gravity_scale`/`damping`/`force` invalidating CCD cache; make `swap_to_port_faithful` lazy.
   - **Falsification test:** 1,000 tumbling boxes + 1 static trimesh (and 256 boxes + 8 `Area3D`s), 600 ticks `--release`. **Kill:** `simd8+parallel` if `< 1.35×` speedup over current features.

### Tier 2 — Major Architectural Multipliers (Med Effort, 2×–10× Subsystem Wins)

6. **Delete 2.07M Redundant Primary Rays + SoA `16 B/px` Surface Split + Mega-Pass Fusion**
   - Pack `(inst_flags, inst_id)` directly in G-buffer/VisBuf (kills `rh_prep`'s 2.07M rays/frame), bind `visbuf_rg32uint` directly as `texture_2d<u32>` (kills `15.8–63.3 MiB` `copy_texture_to_buffer`), split `RaysHouseSurface` (`64 B/px` → SoA `16 B/px`, unlocking native 4K under `128 MiB`!), and fuse `guide` + `nrc_prep` + `pack_prev` + `m2_init/vis` + `resolve+blit` (`~20 → ~7` passes, `~650–800 MiB/frame` saved at 1080p, `4×` at 4K!).
   - **Falsification test:** M5 GPU timestamps at 1080p & 4K. **Kill:** `rh_prep` `< 40%` drop or fused pass `< 12%` GPU win or `HDR MAE` regresses `> 0.0005`.

7. **Swap `haar_nrc` `(1,1,1)` → `soma_had8_nrc` `(8,1,1)` + Live `ProcrustesDeltaTile44` + `rh_soma_fused` `8×8` Halo Refactor**
   - Activate the already-passing Wave 7 standalone modules (`soma_had8_nrc`: `4.19×` smaller shmem, `8`-WG parallel; `ProcrustesDeltaTile44`: `32 → 5.5 B/px`) and refactor `rh_soma_fused_pass` from 16-px/thread serial loop to `8×8` tiled shared-memory halo + WG-culled occluder bitmask.
   - **Falsification test:** 60-frame M5 A/B (`enable_haar_nrc=true`) + standalone `rh_soma_fused` bench. **Kill:** NRC speedup `< 2.0×`, RMSE `> 1.15×`, or `rh_soma_fused` speedup `< 1.8×`.

8. **Native Metal Single-CB Compute Recorder for Rays House (or Local `wgpu-core` Pre-Pass Elision Patch)**
   - Precedent already exists at `continuum_metal_timing.rs:142` (`queue.as_hal::<wgpu::hal::api::Metal>()`). Encode all Rays House compute dispatches into **1 `MTLCommandBuffer` + 1 `MTLComputeCommandEncoder`** — zero Pre-Pass splits, zero `Tracker::new`, zero `RcBlock` storm, and optional `MTLHeap` + `HazardTrackingModeUntracked` + `useHeap:`. Compare against a tiny `[patch.crates-io]` `wgpu-core` patch eliding no-op Metal Pre-Passes across *all* crates.
   - **Falsification test:** 1,000 frames of 16 dummy `8×8×1` compute dispatches comparing (a) 16 `wgpu` passes vs (b) 1 `wgpu` pass vs (c) 1 raw `MTLComputeCommandEncoder` vs (d) patched `wgpu-core`. **Kill:** raw Metal if it saves `< 20%` CPU or `< 50 µs` GPU over 1 `wgpu` pass.

9. **`foreplay-editor` Zero-Clone Tree Cache + Zero-Copy Native `TextureId` on ALL 3D Viewports**
   - Guard `apply_theme`, remove `ui.input(|i| i.clone())`, cache flattened `SceneTreeCache` keyed by revision (`O(N^2) → O(N)`), and extend `tessera_eframe_host::ensure_native_present_registration` to `TesseraVisBufGpuDriven` and `draw_pbr_agx_viewport` (kills `egui-wgpu` `ImageDelta::full` texture recreation!).
   - **Falsification test:** 300 headless frames with 2,000 nodes + 120 frames 1280×720 viewport present. **Kill:** any piece saving `< 5%` UI CPU time or `< 0.5 ms/frame` viewport present.

10. **Persona Zero-Alloc Steady State + `SimDirectRunner` (Bypass `bevy_ecs::Schedule`) + `SlotId(u16)` Buffer Pool**
    - Cache `SkinOpticsVertex` on `PersonaResidentSlot` (move analytical `sin`/`cos` to GPU), reuse cloth capsule & DNA-eval scratch `Vec`s, hoist `joint_delta_quat` out of vertex loops; run headless 120 Hz `SimWorld` via cached `SystemState`s (no `catch_unwind` executor loop); replace `BTreeMap<&'static str>` in `GpuBufferPool` with dense `SlotId(u16)` + bind `PersistentBindTable` at `@group(1)`.
    - **Falsification test:** 1,000 frames of 16 residents (`persona_runtime`), `throughput.rs` 12k ticks (`SimDirectRunner`), and 10k CPU prep frames (`SlotId`). **Kill:** `< 15%` persona, `< 25%` `throughput.rs`, or `< 15 µs/frame` `SlotId`.

---

## Gate 1 / Wave B Execution Readiness

- **Active WIP guardrail:** Dirty files remain in `crates/` from RaysHouse Wave 7 & G5 groom/cloth. Commit or stash before starting Wave B micro-benches in isolated worktrees (`CARGO_TARGET_DIR=/tmp/moonshot-frame-call-xray-<worker>`).
- **Recommended first Wave B sprint (pure falsification, zero prod churn):**
  Run tiny standalone `--release` benches for **Bets #1, #3, #4, #5, and #8** in parallel — each takes minutes to prove or kill with hard numbers (`min/p50/p99` + `black_box`).
