# Scout 1 Report — GPU & `wgpu 30.0.2` / `wgpu-core` / `wgpu-hal` (Metal) Source Audit

- **Scope:** Read-only static audit of `fp-engine` hot per-frame GPU call sites paired directly against upstream registry sources at:
  - `W = ~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f`
  - `wgpu-30.0.2`, `wgpu-core-30.0.2`, `wgpu-hal-30.0.2` (`src/metal/`), `wgpu-types-30.0.2`, `wgpu-naga-bridge-30.0.2`
- **Build/Test Status:** None run (read-only audit per safety rule; active WIP in `crates/`).
- **Important Correction Before Reading:**
  - `device.push_error_scope` / `pollster::block_on(scope.pop())` is **NOT** a GPU stall in `wgpu-core` (`$W/wgpu-30.0.2/src/backend/wgpu_core.rs:1845-1895`). It takes `error_sink.lock()`, looks up `ThreadId::current()`, pops a `Vec`, and returns `Box::pin(ready(scope.error))`. Still noisy in `--release` (heap alloc + mutex per submit in `unified_pipeline.rs:4559,4771,5204,5270,5555,5665,6079,6109,6314,6594` and `persona_gpu.rs:4722,6957`), so gate behind `cfg!(debug_assertions)`, but do **not** expect it to remove GPU bubbles.
  - `frame_pipeline_1000fps.rs` and `sexos_gpu.rs` are **SexOS/Satin pushbuffer models** (Ampere `sm_86` QMD / `0x280`-byte `SatinRootTable` / `Cwbvh8` / `TlasBlasCache` / 3-slot `PipelinedFrameArena`), **not** live macOS Metal/wgpu bypasses. The only live Metal HAL escape hatch in-repo is `crates/foreplay-player/src/continuum_metal_timing.rs:142` (`queue.as_hal::<wgpu::hal::api::Metal>()`).
  - `wgpu-naga-bridge-30.0.2/src/lib.rs` (326 lines) only performs compile-time `wgt::Features` → `naga::valid::Capabilities` mapping (`features_to_naga_capabilities`, line 9); zero per-frame hot cost.

---

## Executive Summary — Top Cost Drivers Per Frame

1. **Compute/Render Pass Explosion = 2× `MTLCommandBuffer`s per Pass on Metal (Empty No-Op Pre-Passes!).** Every `begin_compute_pass` and `begin_render_pass` closes the current `MTLCommandBuffer`, opens a pass CB, closes it, opens a **second** `(wgpu internal) Pre Pass` CB to emit barriers, and swaps it to the front — while Metal's `transition_buffers` and `transition_textures` are **literally empty functions `{}`**. A single `rays_house` encoder with ~15–18 passes produces **~30–36+ `MTLCommandBuffer`s**, and `Queue::submit` calls `cmd_buffer.raw.commit()` on every single one.
2. **`Queue::write_buffer` / `write_texture` Allocates a Brand-New `MTLBuffer` Every Single Call.** `StagingBuffer::new` has zero ring/belt pooling; it invokes Metal `newBufferWithLength_options` + `autoreleasepool` + `contents()` + `memcpy` + `MTLBlitCommandEncoder` + 5 locks per call — even for 16-byte uniforms. `unified_pipeline.rs` alone hits **30** `pool.write_*`/`queue.write_*` sites in `render_frame_inner`, `rays_house` hits **15** in `execute_pre_tonemap`, and `hyper_draw.rs` hits **12–20**.
3. **4–7 Separate `queue.submit()` Calls per Frame in Zero-Copy Mode.** Each submit triggers full `validate_command_buffer` scans, a `(wgpu internal) Transit` `MTLCommandBuffer`, a `PendingWrites` CB if dirty, `block2::RcBlock` + `addCompletedHandler`, `signal_fence.maintain()` (`RwLock` read scan + write retain), and synchronous `device.maintain(PollType::Poll)`.
4. **Hot Per-Frame `create_buffer_init` / `create_bind_group` / `create_buffer` Outside `GpuBufferPool`.** Found in `hyper_draw.rs` (16-byte uniforms + bind groups rebuilt every frame), `nanite_cluster_gpu.rs` (`HiZ::encode_build` + `readback()` creating 4 staging buffers and doing 4 sequential blocking `device.poll` waits), `nanite_frame_graph.rs` (`execute_frame` creating buffers & BGs each call), `persona_gpu.rs` (7 BGs + staging buffer + blocking readback per call), and `wgpu_backend.rs` (all textures/buffers/BGs + blocking staging created per call).
5. **Metal Driver Hazard Tracking Left On + `useResource` HashMap Loops + Pipeline State Churn.** `wgpu-hal` leaves `//TODO: HazardTrackingModeUntracked` on buffers (`device.rs:478`) and query sets (`device.rs:1925`), iterates `std::collections::HashMap` (`resources_to_use`) calling ObjC `useResource` on every `set_bind_group`, runs `update_bind_group_state` 4× per render `set_bind_group` (VS/TS/MS/FS), and clones `Retained<MTLLibrary>` + copies vectors on every `set_compute_pipeline`.

---

## Detailed Findings — `(A) Caller-Side` vs `(B) Engine-Call Modification / Bypass`

### Finding 1 — Every `begin_compute_pass` / `begin_render_pass` Emits 2 `MTLCommandBuffer`s on Metal (CRITICAL)

- **`fp-engine` call sites:**
  - `crates/foreplay-render/src/rays_house/pipeline.rs:6160-6525` — **~15–18 consecutive `enc.begin_compute_pass(...)` calls** inside `rh_frame_encoder` (comment at line 6154 notes "collapsing 4 -> 1 GPU submit", unaware that `wgpu-core` splits every pass into 2 Metal CBs).
  - `crates/foreplay-render/src/nanite_cluster_gpu.rs:5993-6013` — `for lod in (0..lod_count).rev()` opens `2 * lod_count - 1` separate compute passes (`nanite_hierarchy_cull_pass` + `nanite_hierarchy_prepare_dispatch_pass`).
  - `crates/foreplay-render/src/nanite_cluster_gpu.rs:4275-4297` — `HiZPyramid::encode_build` opens `1 + mip_count` separate compute passes (e.g., 11 passes for 1024×1024 = ~22 Metal CBs).
  - `crates/foreplay-render/src/nanite_frame_graph.rs:2132-2207` — 7 consecutive compute passes in `nanite_zero_readback_frame_encoder`.
  - `crates/foreplay-render/src/unified_pipeline.rs:4567,4581,4633,4723,5211,5221,5232,5563,5632,6086,6094,6355,6368,6455,6508` — ~10–15 passes/frame across 4–5 encoders.
  - `crates/foreplay-render/src/persona_gpu.rs:6612,6668,6711,6735,6774,6900` — 6 render passes per offscreen render.
- **Upstream `wgpu-core` / `wgpu-hal` Metal source:**
  - `$W/wgpu-core-30.0.2/src/command/compute.rs:669-676` — `encode_compute_pass` calls `parent_state.raw_encoder.close_if_open()` then `open_pass(...)`.
  - `$W/wgpu-core-30.0.2/src/command/compute.rs:924-953` — closes the compute pass CB, calls `open_pass(Some("(wgpu internal) Pre Pass"))`, runs `fixup_discarded_surfaces` + `CommandEncoder::insert_barriers_from_tracker`, then `close_and_swap()`.
  - `$W/wgpu-core-30.0.2/src/command/render.rs:2314,2725,2765` — identical `open_pass` + `(wgpu internal) Pre Pass` + `close_and_swap()` pattern for every render pass.
  - `$W/wgpu-core-30.0.2/src/command/mod.rs:685-687,746-754,816-828` — `open_pass` always calls `raw.begin_encoding(...)`; `close` pushes a finished `hal::CommandBuffer` to `self.list`; `close_and_swap` calls `self.list.insert(len - 1, cmd_buf)`.
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:479-520` — `begin_encoding` calls `queue.commandBuffer()` / `commandBufferWithUnretainedReferences()` and checks `MAX_COMMAND_BUFFERS = 4096` (`adapter.rs:48,78`).
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:582-591` — `transition_buffers` and `transition_textures` are **empty no-ops (`{}`)**.
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:1685-1755` — every `begin_compute_pass` enters `autoreleasepool`, allocates `MTLComputePassDescriptor::new()` (when `timestamp_query_support` is non-empty, which is true on Apple Silicon), calls `computeCommandEncoderWithDescriptor`, allocates `NSString::from_str(label)`, and calls `setLabel`.
  - `$W/wgpu-hal-30.0.2/src/metal/mod.rs:784-797` — `Queue::submit` loops `for cmd_buffer in command_buffers { cmd_buffer.raw.commit(); }`, committing every single split CB individually into the Metal command queue!
  - Bonus hidden cost: every compute pass creates a fresh `Tracker::new(...)` + `set_size(indices.{buffers,textures}.size())` (`compute.rs:711-728`) and resets `pass.current_bind_groups`, defeating `compute_pass_set_bind_group`'s intra-pass redundancy check (`compute.rs:1257-1267`).
- **(A) Caller-Side Optimization:**
  1. **Coalesce adjacent compute dispatches into a single `ComputePass`!** Inside `rays_house/pipeline.rs:6160-6525`, passes like `prep → guide → m2_init/vis/spat → m3_bounce/shade → nrc → combine → denoiser → resolve → pack_prev_surf → blit` can share 1 (or 2–3 max) `ComputePass` objects whenever they don't alias a buffer as both `STORAGE_READ_ONLY` and `STORAGE_READ_WRITE` in conflicting ways — remember `wgpu` compute passes insert implicit dispatch barriers on Metal for non-conflicting usages, and for read-after-write on the same `STORAGE_READ_WRITE` binding Metal orders dispatches automatically inside a serial `MTLComputeCommandEncoder`! (Already partially done inside `m2_restir_di_pass:6215-6233`, `m3_bounce_shade_pass:6273-6293`, and `haar_nrc_pass:6298-6315` — extend across the whole frame!)
  2. Coalesce `HiZPyramid::encode_build` (`nanite_cluster_gpu.rs:4275-4297`), `nanite_frame_graph.rs:2132-2207`, and `unified_pipeline.rs:5211-5240` (3 passes → 1 pass if `u_ind_diff`/`u_ind_spec` usage conflicts are separated or ping-ponged via dynamic offset / separate storage slot).
  3. Collapse `nanite_cluster_gpu.rs:5993-6013` by keeping persistent GPU work-queue loops (single-pass megakernel / persistent threads) instead of `2 * lod_count - 1` pass boundaries.
- **(B) Engine-Call Modification / Bypass:**
  1. **Patch `wgpu-core` (`compute.rs:924-953`, `render.rs:2725-2765`):** skip opening `(wgpu internal) Pre Pass` when `pending_discard_init_fixups` is empty, `pending_query_resets` is empty, `indirect_validation` is `None`, and the backend reports `ordered_barriers_noop` (Metal!). Even better: keep a single `MTLCommandBuffer` open across passes on Metal instead of calling `end_encoding`/`begin_encoding` between every pass — cuts `MTLCommandBuffer` count and `raw.commit()` calls by **~15×–30×**.
  2. **Native Metal encoder bypass** (via `queue.as_hal::<wgpu::hal::api::Metal>()`, matching `continuum_metal_timing.rs:142`): encode all Rays House + Hi-Z + Nanite cull compute dispatches into **one** `MTLCommandBuffer` and **one** `MTLComputeCommandEncoder` (using `dispatchType: MTLDispatchTypeSerial`, or `Concurrent` + targeted `memoryBarrierWithScope:` only on true RAW edges).

---

### Finding 2 — `Queue::write_buffer` / `write_texture` Allocates a New `MTLBuffer` per Call (CRITICAL)

- **`fp-engine` call sites:**
  - `crates/foreplay-render/src/unified_pipeline.rs` — **30** `pool.write_*` / `queue.write_*` calls inside `render_frame_inner` (lines `3933-6254`), plus `write_texture_2d` at lines `4991,5342,5460,5483,5490,6177`. Note `GpuBufferSlot::write_bytes` (`gpu_scratch.rs:953-973`) calls `queue.write_buffer(buf, 0, bytes)` unconditionally even for small 16–256 B uniforms.
  - `crates/foreplay-render/src/rays_house/pipeline.rs` — **15** `pool.write_*` sites in `execute_pre_tonemap` (lines `5620-6036`, though `pg_cells`/`nrc_*`/`den_lut`/`relight_splats` are dirty-gated).
  - `crates/foreplay-player/src/hyper_draw.rs:2025-2085` — 4–12 `queue.write_buffer` calls on upload (and **4× per spawn** inside `for &idx in &self.pending_spawns` up to 256 spawns = **up to 1,024 `MTLBuffer` allocations in a single frame!!**); also lines `1833-1891,2360-2361`.
  - `crates/foreplay-render/src/nanite_cluster_gpu.rs:5956-5983` — 5 `queue.write_buffer` calls per hierarchy cull (uniforms, state template reset, dispatch args reset, top args).
  - `crates/foreplay-render/src/nanite_frame_graph.rs:836` — 1 `queue.write_buffer` per coalesced dirty instance range.
- **Upstream `wgpu-core` / `wgpu-hal` Metal source:**
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:640-686` (`Queue::write_buffer`) — unconditionally calls `StagingBuffer::new(&self.device, data_size)` (line 661), copies CPU→staging (line 665), locks `snatchable_lock.read()` (line 669), `pending_writes.lock()` (line 670), `device.trackers.lock()` (`write_staging_buffer_impl`, line 803), `buffer.map_state.lock()` (line 762), and `buffer.initialization_status.write()` (line 840).
  - `$W/wgpu-core-30.0.2/src/resource.rs:1264-1287` (`StagingBuffer::new`) — calls `device.raw().create_buffer(&stage_desc)` + `map_buffer()` **fresh on every single call**. There is **no** staging ring, belt, or slab allocator anywhere in `wgpu-core 30.0.2`.
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:465-492` — `create_buffer` enters `autoreleasepool`, calls Metal `newBufferWithLength_options(size, StorageModeShared | CPUCacheModeWriteCombined)`, creates an `NSString` label if set, increments `counters.buffers`, and later destroys the buffer during `device.maintain(Poll)` after GPU completion.
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:956-982` (`Queue::write_texture`) — same per-call `StagingBuffer::new`, plus row-by-row copy when `stage_bytes_per_row != bytes_per_row`, plus `clear_texture` if partially uninitialized.
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:820-831` — every `write_buffer` appends a `copy_buffer_to_buffer` onto `PendingWrites`'s encoder, which opens a Metal `MTLBlitCommandEncoder` (`wgpu-hal-30.0.2/src/metal/command.rs:236`) and prepends an extra `MTLCommandBuffer` onto the next `Queue::submit` (`queue.rs:1688-1695`).
- **(A) Caller-Side Optimization:**
  1. **Coalesce all per-frame uniform/small uploads into one contiguous `FrameUploadArena` (single `Vec<u8>` + single `queue.write_buffer` per frame with 256-byte dynamic offsets, or `wgpu::util::StagingBelt`)** — turns 30+ `MTLBuffer` allocations/frame into **1**.
  2. Fix `hyper_draw.rs:2058-2085`: never loop `queue.write_buffer` up to 256× per spawn! Pack dirty spans or upload into a single staging slice + GPU scatter compute dispatch.
  3. Replace `nanite_cluster_gpu.rs:5962-5983` state/args `queue.write_buffer` resets with `encoder.clear_buffer` or a tiny compute reset inside the cull pass.
  4. Skip `GpuBufferSlot::write_bytes` (`gpu_scratch.rs:953`) when payload bytes match a cached hash/epoch (dirty-flag uniforms like `u_hdr_comb_u`, `u_tonemap_u`, `rh_u` parts that don't change).
- **(B) Engine-Call Modification / Bypass:**
  1. **Apple Silicon UMA Zero-Copy Ring (Metal HAL bypass / `MTLStorageModeShared`):** On Apple Silicon, CPU and GPU share physical DRAM. Replace `StorageModePrivate` + `StagingBuffer` + `MTLBlitCommandEncoder` copies for per-frame uniforms, instance deltas, and `pending_spawns` with a **triple-buffered persistent `StorageModeShared` ring buffer** written directly via `contents()` pointer (`ptr::copy_nonoverlapping`), guarded by the frame fence — **0 `MTLBuffer` allocs, 0 blit encoders, 0 `PendingWrites` CBs, 0 copies**.
  2. Upstream `wgpu-core` patch: add a power-of-two/bump staging arena in `PendingWrites` (like `StagingBelt` baked into `Queue`) so `StagingBuffer::new` only hits `newBufferWithLength_options` when the ring wraps or exceeds block size.

---

### Finding 3 — 4–7 Separate `queue.submit()` Calls per Frame in Zero-Copy Mode (HIGH)

- **`fp-engine` call sites:**
  - `crates/foreplay-render/src/unified_pipeline.rs`:
    - Submit 1: `unified_geometry_shadow_encoder` (`:4770`)
    - Submit 2: `unified_deferred_lighting_encoder` (`:5269`)
    - Submit 3: `unified_rays_house_seam_encoder` (`:6108`) — when rays active
    - Submit 4: `rh_frame_encoder` (`rays_house/pipeline.rs:6525`) — plus Submit 5 (inside `sr.upscale_resident_buffers_with_reactive`, `:6556`) and Submit 6 (`rh_blit_final_encoder`, `:6601`) when `use_sr` is true!
    - Submit 5 (or 7 with SR): `unified_tonemap_encoder` (`:6593`)
    - (BlockingCapture adds another submit at `:5664` for `unified_gdshader_particle_encoder`.)
  - Total steady-state **zero-copy** submits: **3** (no rays), **5** (rays, no SR), **7** (rays + SR).
- **Upstream `wgpu-core` / `wgpu-hal` Metal source:**
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:1255-1315` (`validate_command_buffer`) — locks `snatchable_lock`, `command_indices.write()`, checks every used buffer's `map_state.lock()`, checks every used texture, query set, and **every bind group ever touched in the encoder even if replaced** (`TODO(wgpu#8510)`, line 1303).
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:1402-1444` — opens **another** `(wgpu internal) Transit` `MTLCommandBuffer`, locks `device.trackers`, runs `insert_barriers_from_device_tracker`, closes & pushes to index 0 (`close_and_push_front`).
  - `$W/wgpu-core-30.0.2/src/device/queue.rs:1461` — calls `self.device.maintain(wgt::PollType::Poll, snatch_guard)` synchronously at the end of **every** `queue.submit()`.
  - `$W/wgpu-hal-30.0.2/src/metal/mod.rs:737-761` — allocates `block2::RcBlock`, attaches `raw.addCompletedHandler(...)`, calls `signal_fence.maintain()` (`RwLock::read` scan over `pending_command_buffers` calling `cmd_buf.status()` + `RwLock::write().retain(...)`).
  - `$W/wgpu-hal-30.0.2/src/metal/mod.rs:784-797` — commits all CBs in `executions` (including `PendingWrites` + `Transit` + 2× CB per pass).
- **(A) Caller-Side Optimization:**
  1. Thread a single `&mut wgpu::CommandEncoder` through `geometry_shadow → deferred_lighting → rays_house_seam → rays_house (incl. SR + blit) → tonemap_resolve`! Stage all frame uploads (`write_buffer`) **before** starting the encoder (or via the single `FrameUploadArena`), collapsing **5–7 `queue.submit()` calls → 1 `queue.submit()`/frame** (and eliminating 4–6 `(wgpu internal) Transit` CBs, 4–6 `RcBlock` completion handlers, 4–6 `validate_command_buffer` sweeps, and 4–6 `device.maintain(Poll)` calls).
  2. In `rays_house/pipeline.rs:6545-6601`, pass `&mut enc` into `sr.upscale_resident_buffers_with_reactive` and keep `blit_final` in the same encoder when `use_sr` is true.
  3. Notice `unified_pipeline.rs:3156` (`AsyncStagingRing::poll_harvest_ready`) calls `device.poll(PollType::Poll)` even though `Queue::submit` already ran `maintain(Poll)` at the end of the previous frame — minor, but worth noting if harvesting right after submit.
- **(B) Engine-Call Modification / Bypass:**
  1. Replace `signal_fence.maintain()` polling + per-submit `RcBlock` overhead with a single per-frame `MTLSharedEvent` signal (only 1 completion handler per frame, not 5–7).
  2. Bypass `wgpu::Queue::submit` validation loops altogether on trusted internal render passes via a single raw `MTLCommandBuffer` committed once per frame (`queue.as_hal::<wgpu::hal::api::Metal>()`).

---

### Finding 4 — Per-Frame `create_buffer_init`, `create_bind_group`, `create_buffer`, and Blocking `readback()` Outside `GpuBufferPool` (HIGH)

- **`fp-engine` call sites:**
  - `crates/foreplay-player/src/hyper_draw.rs:2149-2176` & `:2189-2221` — **every frame**, calls `device.create_buffer_init` (`d2v_u`, `fade_u` — 16 B each!) + `device.create_bind_group` (`d2v_bg`, `fade_bg`). Never pooled!
  - `crates/foreplay-render/src/nanite_cluster_gpu.rs:4259-4272` — `HiZPyramid::encode_build` calls `device.create_bind_group` (`nanite_hiz_from_depth_bg`) on **every** build.
  - `crates/foreplay-render/src/nanite_cluster_gpu.rs:6029-6127` (`GpuHierarchyCullPipeline::readback`) — allocates 2–4 fresh `MAP_READ` staging buffers, issues 2 separate `create_command_encoder` + `queue.submit()`, and calls `read_mapped_bytes` **4 separate times** (each calling `device.poll(wait_indefinitely())` instead of batching via `map_and_wait_read_buffers`). Same pattern at lines `5034-5111`.
  - `crates/foreplay-render/src/nanite_frame_graph.rs:1275-1389` (`execute`) and `:1846-2126` (`execute_frame`) — creates ~10+ GPU buffers and 4 bind groups per invocation instead of keeping a persistent `GpuBufferPool`.
  - `crates/foreplay-render/src/persona_gpu.rs:5884,6223,6518,6534,6557,6579,6926` — creates 7+ bind groups, uploads textures (`write_texture` `:6488`), allocates `staging_buffer` (`:6926`), and does synchronous `map_async` + `device.poll(Wait)` (`:6963-6970`) per call.
  - `crates/foreplay-render/src/wgpu_backend.rs:2613-3346` (`render_scene_clustered_internal`) — creates all 5 textures, 4+ buffers, 7+ bind groups, 1–2 `MAP_READ` staging buffers, and blocks on `device.poll(Wait)` on every single call (legacy offscreen path; avoid calling per frame).
  - `crates/foreplay-render/src/rays_house/pipeline.rs:4187-4262,4871-4927` — diagnostic readbacks each spin a fresh encoder + `submit` + `poll(wait_indefinitely())`.
- **Upstream `wgpu-core` / `wgpu-hal` Metal source:**
  - `$W/wgpu-core-30.0.2/src/device/resource.rs:3370-3459` (`create_bind_group`) — allocates **8 separate heap containers** (`dynamic_binding_info`, `late_buffer_binding_sizes` `FastHashMap`, `buffer_init_actions`, `texture_init_actions`, `hal_entries`, `hal_buffers`, `hal_samplers`, `hal_textures`, `hal_tlas_s`, `hal_external_textures`; note upstream `// TODO: arrayvec/smallvec, or re-use allocations` at line 3392), acquires `snatchable_lock.read()`, validates every binding against `layout.entries`.
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:984-1065` (`create_bind_group`) — enters `autoreleasepool`, loops **all 5 stages (`vs`, `fs`, `cs`, `ts`, `ms`)**, performs linear `desc.layout.entries.iter().find(...)` per entry, inserts into **`std::collections::HashMap`** (`resources_to_use`, SipHash!), and in the bindless path (`layout.count.is_some()`, line 1020) allocates a new `MTLBuffer` argument buffer (`8 * count` bytes).
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:465-492` (`create_buffer`) — Metal `newBufferWithLength_options` kernel/driver alloc per `create_buffer_init`.
- **(A) Caller-Side Optimization:**
  1. Move `hyper_draw.rs`'s `d2v_u`, `d2v_bg`, `fade_u`, `fade_bg` into `FernbankCausalFieldGpu` and key rebuilds on `depth_view` / `visbuf_buf` generation (0 allocs/frame!).
  2. Cache `from_depth_bg` in `HiZPyramid` keyed by depth view generation/id.
  3. In `nanite_cluster_gpu.rs:6029-6127`, pool staging buffers and replace 4 `read_mapped_bytes` calls with a single `map_and_wait_read_buffers(device, &[...])` (already exists at `gpu_scratch.rs:619`!). Better: eliminate CPU readback in steady state via indirect draws.
  4. Migrate `nanite_frame_graph.rs` (`execute_frame`) and `persona_gpu.rs` onto `GpuBufferPool` when called repeatedly.
- **(B) Engine-Call Modification / Bypass:**
  1. **Direct Metal Argument Buffers / Bindless (`metal::Buffer::gpuAddress` + `gpuResourceID`):** Instead of `wgpu-core`'s 8-Vec validation + 5-stage `HashMap` bind group creation, write raw 64-bit `gpuAddress()` / `gpuResourceID` slots into one persistent `StorageModeShared` table (matches `rays_house/handle_table.rs` conceptually, minus `wgpu-core`'s per-BG indirection).
  2. Upstream `wgpu-hal` Metal patch: replace `std::collections::HashMap` for `resources_to_use` (`metal/mod.rs:1022`) with `SmallVec` / `FastHashMap` and skip `layout.entries.iter().find` with sorted indexing.

---

### Finding 5 — `set_bind_group` Redundancy & `useResource` / 4-Stage Dispatch Overhead on Metal (MEDIUM-HIGH)

- **`fp-engine` call sites:**
  - `crates/foreplay-render/src/rays_house/pipeline.rs:6160-6525` — **30** `set_bind_group` calls across 15+ compute passes (pass reset clears `current_bind_groups`).
  - `crates/foreplay-render/src/unified_pipeline.rs:4607-4625` (shadow loop), `:4670-4690` (G-buffer MRT draw loop — calls `set_bind_group(2, mbg, &[offset])` + `set_bind_group(3, material_bg, &[])` per item!).
  - `crates/foreplay-render/src/persona_gpu.rs` — **26** `set_bind_group` calls across 6 render passes.
- **Upstream `wgpu-core` / `wgpu-hal` Metal source:**
  - `$W/wgpu-core-30.0.2/src/command/pass.rs:138-181` (`flush_bindings_helper`) — for every rebound group, locks `action.buffer.initialization_status.read()` for every buffer in the BG, registers texture init actions, extends `as_actions`, and calls `raw_encoder.set_bind_group`.
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:1088-1182` (`set_bind_group`) — in render passes, calls `update_bind_group_state` **4 times unconditionally** (Vertex, Task, Mesh, Fragment) even when Task/Mesh shaders aren't used! Then iterates `group.resources_to_use` calling ObjC `useResource_usage_stages` / `useResource_usage` on every indirect resource.
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:310-415` (`update_bind_group_state`) — for every `Storage` binding with a runtime-sized array, inserts into `storage_buffer_length_map` (`FastHashMap`), then calls `make_sizes_buffer_update` + ObjC `setBytes_length_atIndex`.
- **(A) Caller-Side Optimization:**
  1. Sort G-buffer draws (`unified_pipeline.rs:4670-4690`) by `imported_material` bind group so `set_bind_group(3, ...)` only fires on material change (not per draw), and collapse per-item `set_bind_group(2, ...)` into instanced/indirect draws (like `multimesh_gbuffer_pipeline` already does at `:4693-4716`!).
  2. Coalesce compute passes (Finding 1A) so `compute_pass_set_bind_group`'s existing dedup (`compute.rs:1257`) can skip unchanged bind groups across dispatches.
- **(B) Engine-Call Modification / Bypass:**
  1. Upstream `wgpu-hal` Metal patch: guard `Task`/`Mesh` `update_bind_group_state` calls behind `self.shared.private_caps.mesh_shaders && pipeline_has_mesh` (`metal/command.rs:1107-1121`), and replace `resources_to_use: HashMap` with a flat `Vec<(NonNull<...>, UseResourceInfo)>` scanned linearly (faster + batched `useResources:count:usage:` instead of N ObjC message sends!).
  2. On Metal 3 / Apple Silicon, use a single resident `MTLHeap` (`encoder.useHeap(...)` once per pass instead of N `useResource` calls per bind group!).

---

### Finding 6 — Metal `HazardTrackingModeTracked` Left On Everywhere (MEDIUM)

- **Upstream `wgpu-hal` Metal source:**
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:478` — `//TODO: HazardTrackingModeUntracked` on `create_buffer`! (Only bindless argument buffers at line 1026 opt into `HazardTrackingModeUntracked`.)
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:560-595` — `create_texture` never sets `MTLHazardTrackingMode::Untracked`.
  - `$W/wgpu-hal-30.0.2/src/metal/device.rs:1925` — `//TODO: HazardTrackingModeUntracked` on occlusion query buffers.
- **Why it hurts:** `wgpu-core` already maintains a full state machine (`Tracker`) and emits pass boundaries/splits, yet Metal's driver *also* performs automatic per-resource hazard tracking across every encoder and `useResource` call on Apple Silicon. That forces redundant GPU serialization barriers and CPU driver bookkeeping across all 30+ split CBs.
- **(A) Caller-Side Optimization:** Fewer passes & fewer buffers (Findings 1A, 2A, 4A) reduce the number of resource edges Metal's tracker must inspect.
- **(B) Engine-Call Modification / Bypass:** Patch `wgpu-hal` Metal (`device.rs:478,582,1925`) to allocate pooled render targets / storage buffers out of `MTLHeap` with `HazardTrackingModeUntracked`, emitting explicit `memoryBarrierWithScope:` / `MTLFence` **only** on true RAW/WAW edges. (Note: must pair with removing the no-op barrier assumption if running multiple encoders concurrently.)

---

### Finding 7 — `set_compute_pipeline` Clones `Retained<MTLLibrary>` & Copies Metadata Vecs Every Switch (MEDIUM-LOW)

- **Upstream `wgpu-hal` Metal source:**
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:1762-1806` — `set_compute_pipeline` calls `self.state.stage_infos.cs.assign_from(&pipeline.cs_info)` (`metal/mod.rs:1100-1112`), which:
    - retains/clones `Option<Retained<MTLLibrary>>` (ObjC `objc_retain` + `objc_release` every switch!),
    - clears & copies `sized_bindings`, `vertex_buffer_mappings`, and `work_group_memory_sizes`,
    - recomputes and calls `setBytes_length_atIndex` for `_buffer_sizes`.
  - `$W/wgpu-hal-30.0.2/src/metal/command.rs:1290-1360` — same `assign_from` + unconditional `setFrontFacingWinding`, `setCullMode`, `setTriangleFillMode`, `setDepthClipMode`, `setDepthStencilState`, `setDepthBias` on every render pipeline switch (no dirty cache).
- **(A) Caller-Side Optimization:** Batch draws/dispatches by pipeline (avoid ping-ponging pipelines inside loops like `nanite_cluster_gpu.rs:5993-6013`, and fuse multi-stage compute shaders where register pressure allows — extending the `fused_den_pipe` win at `rays_house/pipeline.rs:6385`).
- **(B) Engine-Call Modification / Bypass:** In `wgpu-hal` Metal (`mod.rs:1100-1112`), store `Arc<PipelineStageInfo>` or a raw pointer/index instead of cloning `MTLLibrary` + 3 `Vec`s per switch, and dirty-check rasterizer state in `set_render_pipeline`. Also prefer fixed-size structs or WGSL array lengths passed in uniform buffers instead of runtime-sized `array<T>` where feasible, to drop `sizes_buffer` `FastHashMap` lookups + `setBytes`.

---

### Finding 8 — Debug-Only Trap: `VALIDATION_INDIRECT_CALL` Injects GPU Validation Compute Shaders (LOW in `--release`, HIGH in Debug)

- **`fp-engine` call sites:**
  - `crates/foreplay-render/src/unified_pipeline.rs:4706,5608,6405` (`draw_indexed_indirect` / `draw_indirect`), `nanite_cluster_gpu.rs:5999` (`dispatch_workgroups_indirect`), `nanite_frame_graph.rs:2174` (`dispatch_workgroups_indirect`).
  - `crates/foreplay-player/src/oxide_mst_view.rs:14453`, `gaussian_spray.rs:426`, `temple_gpu/tests.rs:164` use `from_env()` / `with_env()` (honors `WGPU_VALIDATION_INDIRECT_CALL`).
- **Upstream source:**
  - `$W/wgpu-types-30.0.2/src/instance.rs:223,244-272` — `InstanceFlags::default()` is `empty()` in `--release`, `debugging()` (includes `VALIDATION_INDIRECT_CALL`) in debug builds.
  - `$W/wgpu-core-30.0.2/src/command/compute.rs:1080-1158` — when enabled, **every** `dispatch_workgroups_indirect` swaps to `params.pipeline`, pushes immediates, binds 2 BGs, runs a `[1,1,1]` GPU compute shader, and restores pipeline & bindings!
  - `$W/wgpu-core-30.0.2/src/command/render.rs:2747-2760` — injects an indirect draw validation compute pass into `(wgpu internal) Pre Pass`.
- **(A) Caller-Side:** Ensure `--release` benchmarks never pass `WGPU_VALIDATION_INDIRECT_CALL=1` and know debug-mode indirect timings include validation shaders (plus `push_error_scope` overhead).
- **(B) Bypass:** None needed for `--release` (already disabled by default).

---

## Ranked Top 8 Wild Bets / Moonshot Optimizations

| Rank | Wild Bet | Target Finding | Expected Impact | Standalone `--release` Falsification Micro-Benchmark & Kill Criterion |
|---:|---|---|---|---|
| **1** | **Single-CB Native Metal Compute Recorder for Rays House** — drop into `queue.as_hal::<wgpu::hal::api::Metal>()` (`continuum_metal_timing.rs:142` precedent) to encode all 15+ Rays House dispatches into **1 `MTLCommandBuffer` + 1 `MTLComputeCommandEncoder`** (serial, zero Pre-Pass splits, zero `wgpu-core` `Tracker::new`/`commit()` loop). | F1, F3 | **30–36 CBs → 1 CB**; cuts CPU encode+commit overhead dramatically & removes inter-CB scheduling bubbles on Apple Silicon. | Time 1,000 frames of 16 dummy `8×8×1` no-op compute dispatches (1920×1080-sized buffer bindings): (a) 16 `begin_compute_pass` in 1 `wgpu::CommandEncoder` vs (b) 1 `wgpu::ComputePass` vs (c) 1 raw `MTLComputeCommandEncoder`. **Kill criterion:** raw Metal or 1-pass saves `< 20%` CPU submit+encode time or `< 50 µs/frame` GPU wall time on M-series Metal. |
| **2** | **Single-Submit `UnifiedSceneRenderer` Frame Encoder** — pass one `&mut CommandEncoder` across `geometry_shadow → deferred_lighting → rays_seam → rays_house (+SR+blit) → tonemap`, hoisting all uploads ahead. | F3 | **5–7 `queue.submit()` → 1/frame**; deletes 4–6 Transit CBs, `RcBlock`s, `validate_command_buffer` sweeps, and `maintain(Poll)` calls. | Time 1,000 steady-state zero-copy frames (same scene, empty/small draws) comparing 5 sequential `queue.submit()` calls vs 1 fused `queue.submit()`. **Kill criterion:** saves `< 40 µs/frame` CPU + GPU wall time. |
| **3** | **Triple-Buffered UMA `MTLStorageModeShared` Upload Ring (Bypass `PendingWrites` + `StagingBuffer::new`)** — write per-frame uniforms, dynamic offsets, and `hyper_draw` spawn deltas directly via CPU pointer on Apple Silicon instead of `queue.write_buffer`. | F2 | **30+ `newBufferWithLength_options` + `MTLBlitCommandEncoder` → 0 allocs, 0 blits, 0 copies/frame** (up to 1,024→0 on `hyper_draw` spawn spikes!). | Time 1,000 iterations of 30× 256-byte uploads + 1 compute dispatch: (a) 30× `queue.write_buffer` vs (b) 1 coalesced `queue.write_buffer` vs (c) direct memcpy into 3× `StorageModeShared` ring slot. **Kill criterion:** (c) beats (b) by `< 15 µs/frame` (meaning coalescing alone captures the win and Metal bypass isn't worth the complexity). |
| **4** | **Patch `wgpu-core` Locally (`[patch.crates-io]`): Elide `(wgpu internal) Pre Pass` & Keep One `MTLCommandBuffer` Open on Metal** — when fixups/resets/indirect-val are empty and backend barriers are no-ops. | F1, F3 | Cuts **2× `MTLCommandBuffer`s → 1** across **every** crate in `fp-engine` (Editor, Player, Fernbank, Rays House, Nanite, Persona) with zero caller rewrite. | Micro-bench 10 passes (5 compute + 5 empty render) in 1 encoder against patched vs stock `wgpu-core`, measuring CPU encode+submit time and Metal System Trace CB count. **Kill criterion:** `< 25%` encode+submit win vs stock `wgpu-core` (after applying Caller-Side Bet 1/2). |
| **5** | **`MTLHeap` + `HazardTrackingModeUntracked` + `useHeap:`** — allocate pooled render/storage targets in one untracked Metal heap and call `useHeap:` once per pass instead of N `useResource:` HashMap iterations. | F5, F6 | Eliminates driver automatic hazard tracking overhead and replaces N ObjC `useResource` calls/BG with 1 `useHeap:` per pass. | Raw `objc2-metal` bench: 10 chained compute passes touching 32 storage buffers each under `HazardTrackingModeTracked` + per-buffer `useResource` vs `MTLHeap` `Untracked` + `useHeap` + minimal `memoryBarrierWithScope:`. **Kill criterion:** `< 5%` GPU+CPU win on M5 Metal. |
| **6** | **True Zero-Readback Nanite Hierarchy Cull + Single-Pass Persistent Frontier** — replace `2 * lod_count - 1` pass ping-pongs (`nanite_cluster_gpu.rs:5993-6013`), 5 `write_buffer` resets, and 4-poll `readback()` (`:6029-6127`) with 1 `ComputePass` (or persistent workgroup loop) + `clear_buffer` + GPU-only indirect draw. | F1, F2, F4 | Eliminates `~7`–`15` split Metal CBs/frame, 5 staging allocs, and 4 blocking `device.poll` stalls when queried. | Time 1,000 hierarchy culls (4 LODs, 64K clusters) comparing loop-of-7-passes vs 1 fused pass (with GPU-side `memoryBarrier` / persistent queue) + `clear_buffer`. **Kill criterion:** `< 15%` frame-time reduction or persistent loop stalls on Apple Silicon SIMD occupancy. |
| **7** | **Eliminate `hyper_draw.rs` / `HiZPyramid` Per-Frame Alloc Churn & Sort G-Buffer Material BGs** — pool `d2v_u`/`d2v_bg`/`fade_u`/`fade_bg` (`hyper_draw.rs:2149-2221`), cache `from_depth_bg` (`nanite_cluster_gpu.rs:4259`), coalesce `pending_spawns` uploads, and sort `unified_pipeline.rs:4670` draws by material BG. | F4, F5 | Zero `create_buffer_init` / `create_bind_group` per frame; fixes spawn-spike cliffs (up to 1,024 `write_buffer`s → 1); cuts `set_bind_group(3)` calls. | Time 1,000 frames of `hyper_draw` causal field step + 256 spawns (before/after pooling + coalescing) and read `device.get_internal_counters()` (`foreplay-render` dev-dep `counters`). **Kill criterion:** delta `buffers`/`bind_groups` is already 0 without spawns and spawn spike `< 50 µs`. |
| **8** | **Zero-Overhead `wgpu-hal` Metal BindGroup & Pipeline-Switch Fast Path** — cache `Arc<PipelineStageInfo>` (no `MTLLibrary` retain/release or Vec copies on `set_compute_pipeline`), skip Task/Mesh `update_bind_group_state` on non-mesh pipelines, replace `HashMap` `resources_to_use` with flat `Vec` + batched `useResources:count:usage:`. | F4, F5, F7 | Cuts CPU cost per `set_bind_group` and `set_pipeline` across draw-heavy G-buffer/shadow/persona passes (~30–50% less ObjC/hash traffic). | CPU-only bench: encode 500 draws alternating 4 render pipelines and 8 bind groups (no GPU wait) before/after `wgpu-hal` patch. **Kill criterion:** saves `< 20 µs` per 500-draw encode (dominated by GPU instead of CPU encode). |

---

## Already Good / Do Not Touch

- **`GpuBufferPool` / `GpuBufferSlot` / `CachedTexture2D`** (`crates/foreplay-render/src/gpu_scratch.rs:890-1428`): Grow-only buffers, cached views, FNV-1a generation-keyed bind groups — guarantees 0 steady-state `create_buffer` / `create_texture` / `create_bind_group` calls in `unified_pipeline.rs` and `rays_house/pipeline.rs` (51 pooled/dirty-gated sites; static tables `rh_pg_cells`, `rh_nrc_*`, `rh_den_lut`, `rh_relight_splats` upload once).
- **`AsyncStagingRing`** (`crates/foreplay-render/src/unified_pipeline.rs:3155-3228`): Double-buffered non-blocking `map_async` ring with `PollType::Poll`; zero `wait_indefinitely()` stalls on `ZeroCopy` / `AsyncStagingRing` paths.
- **`map_and_wait_read_buffers`** (`crates/foreplay-render/src/gpu_scratch.rs:619-642`): Already batches N buffer maps under a single `device.poll(wait_indefinitely())` (just migrate stragglers like `nanite_cluster_gpu.rs:6029-6127` onto it!).
- **Rays House fused denoiser & 4→1 submit collapse** (`crates/foreplay-render/src/rays_house/pipeline.rs:6154-6525,6385-6399`): Already fused `denoiser_temp` + `denoiser_unet` into `fused_den_pipe` and eliminated 3 redundant `queue.submit()` calls when `!use_sr`.
- **Rays House `ensure_pipeline_bind_groups`** (`crates/foreplay-render/src/rays_house/pipeline.rs:7213+`): Generation-hashed; avoids recreating bind groups in steady state.
- **`unified_pipeline.rs` MultiMesh indirect draws** (`:4693-4716`): Already uses `draw_indexed_indirect` per LOD instead of per-instance `set_bind_group`.
- **`nanite_frame_graph.rs:824-844` (`flush_to_gpu`)**: Already coalesces contiguous dirty instance ranges before upload (still worth feeding into a single staging arena per Bet 3).
- **`InstanceFlags::from_build_config()`** (`$W/wgpu-types-30.0.2/src/instance.rs:244-272`): Already `empty()` in `--release`, so indirect validation compute shaders are off in release builds.
- **`compute_pass_set_bind_group` dedup** (`$W/wgpu-core-30.0.2/src/command/compute.rs:1246-1267`): Already skips redundant bind group changes within a single compute pass (just coalesce passes so it can fire!).
- **`continuum_metal_timing.rs:142`**: Clean existing `queue.as_hal::<wgpu::hal::api::Metal>()` precedent — reuse this pattern for Bet 1 / Bet 3 instead of inventing a new escape hatch.
- **`wgpu-naga-bridge-30.0.2/src/lib.rs`**: Compile-time capability mapping only; zero hot-path overhead.
- **`device.push_error_scope` / `scope.pop()`**: Cheap CPU mutex/map/Box (not a GPU stall), though easy cleanup to gate with `cfg!(debug_assertions)`.
