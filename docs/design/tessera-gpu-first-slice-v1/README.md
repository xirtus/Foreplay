# Tessera T-A blocking slice — GPU-resident compressed VisBuf output texture (v1)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** G3 → Lane L1 `tessera-gpu-slice`
**Status:** **blocking piece implemented and proven; T-A gate NOT closed; T-01 NOT closed; no
visible-frame receipt.** This document records a slice result and its exact limits, not a
closure claim.

The brief ([`continuum-tessera-next-wave-brief.md`](../continuum-tessera-next-wave-brief.md) §1)
allowed the blocking piece when the full T-A slice is too large: *"implement the blocking piece
(GPU texture output / no CPU geometry readback for the draw path) with a runnable proof and
leave the rest precisely documented."* That is what landed.

## 1. What landed

### `crates/foreplay-render/src/nanite_compressed_visbuf.rs`

New **`HardwareCompressedVisBufRenderer`** — a steady-state, GPU-resident owner of one
compressed-visibility scene.

* Built **once** by `new(device, width, height, pool, work_items, instances)` (or
  `new_with_composite_format(..., composite_format)` for a different non-sRGB target): the four
  compiled compute pipelines, all static scene buffers (work items, `PackedClusterPool` headers /
  vertex words / index words, instances), all uniform buffers, depth / payload / RGBA8 storage
  buffers, routing buffer, all bind groups, the resolved **`Rgba8Unorm` output texture**, the
  fullscreen composite pipeline and its bind group.
* `render(device, queue, view_proj, raster_config, shade_config, city_lights)` is the draw path.
  It only calls `queue.write_buffer` for the three uniform blocks, creates a command encoder,
  records the existing **clear → compressed SW raster → finalize HW args → shade** compute passes,
  records a GPU **`copy_buffer_to_texture`** into the output texture and submits. It creates
  **no** buffer, texture, bind group, shader, pipeline or staging allocation, and performs **no
  CPU readback / `map_async`**.
* `render_and_composite(device, queue, target_view, ...)` does the same plus records a
  fullscreen-triangle composite that samples the output texture into a caller-owned non-sRGB
  view (a `Rgba8Unorm` view such as the editor's `ZeroCopyViewportBridge::texture_view()`),
  all in one submission. `composite_into_view(encoder, target_view)` is the encoder-level
  variant.
* `output_texture()` / `output_view()` expose the GPU-resident texture; `dispatch_counts()`
  returns the actual workgroup grids / composite draw the path issues; `vram_stats()` reports
  the compressed geometry accounting.
* `read_back_frame(device, queue)` is **verification-only**: it allocates staging buffers,
  copies the output texture + depth/payload/routing buffers and maps them, returning the same
  `CompressedVisBufFrameOutput` shape as the existing `execute()`. It is deliberately separate
  from `render()` / `render_and_composite()` and must not be called on a draw path.
* New WGSL: `COMPRESSED_VISBUF_COMPOSITE_WGSL` (fullscreen triangle + `textureSample`; nearest
  sampling, row 0 = top).
* Raster / shade uniform construction was factored into `build_raster_uniforms` /
  `build_shade_uniforms`; `execute()` now calls the same helpers (identical values).
* **Limit:** `width * 4` must be a multiple of `COPY_BYTES_PER_ROW_ALIGNMENT` (256), i.e.
  `width` must be a multiple of 64; constructor returns a typed error otherwise. The composite
  target format must be **non-sRGB** (the shade pass already emits sRGB-encoded 8-bit values).
* **Unchanged:** the existing `execute()` (per-call buffer creation + CPU vectors) and
  `execute_on_device()` (constructs a pipeline per call) stay exactly as they were and remain
  the test/verification path. No cap was raised: `MAX_COMPRESSED_WORK_ITEMS = 2048`.

New unit test in the same file:
`compressed_visbuf_gpu_resident_texture_output_matches_execute_and_composites`
(192×128, 2 clusters): asserts the exact dispatch grids, bit-identical `rgba8` / `depth_bits` /
`payloads` / routing counters against `execute()`, bit-identical second frame on the same
persistent resources, and that the composited view read back equals the visbuf output texture.

### `crates/foreplay-player/src/bin/tessera_gpu_first_slice.rs` (new proof binary)

Reads a real authored GLB (default: shipped `rainline/data/beech-2.glb`, 5,708 triangles,
3 static primitives), applies node world transforms, chunks every primitive into
attribute-bearing `PackedClusterPool` clusters via `push_cluster`
(`ClusterVertexProfile::Full12B`, ≤128 tris and ≤256 unique verts per cluster, constant material
override per primitive), builds **one** `HardwareCompressedVisBufRenderer`, submits warm frames,
takes a verification snapshot, composites the output texture into a separate view and asserts
byte equality, then draws the same world-space mesh through the existing **uncompressed
`UnifiedSceneRenderer`** from the same camera as the legacy control. It writes
`receipt.json`, `visbuf_frame.png`, `composite_view.png`, `legacy_control.png` and
`visbuf_depth.png`.

It also checks the wgpu validation error scope around construction and the GPU-only render
loop, refuses a `DeviceType::Cpu` adapter, and records `sw_clusters_count` /
`hw_clusters_count` (the un-rasterized HW-routed triangles) with the receipt.

Exact command used:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-slice-target \
  cargo run -p foreplay-player --bin tessera_gpu_first_slice -- \
  --out docs/design/tessera-gpu-first-slice-v1 \
  --mesh crates/foreplay-player/src/bin/rainline/data/beech-2.glb \
  --width 1024 --height 576 --warmup-frames 4
```

## 2. Measured result

See [`receipt.json`](receipt.json) for the authoritative values. Summary (filled by the run):

- **Adapter / device:** see `adapter` in the receipt (name, backend, `device_type`, driver).
  The proof refuses `DeviceType::Cpu`; no software-fallback result is accepted.
- **Mesh:** 5,708 triangles, 3 static primitives; clusters ≤128 tris each.
- **Dispatch grids:** see `dispatch_counts` (clear, raster, finalize, shade workgroups and the
  3-vertex composite draw).
- **Coverage / depth vs legacy control:** see `coverage` and `depth_agreement`
  (`mask_iou`, `mean_abs_depth_ndc`, `p95_abs_depth_ndc`, `pearson_r`).
- **Readback facts:** `readback.draw_path_staging_buffers = 0`,
  `draw_path_map_async_calls = 0`, `draw_path_geometry_readbacks = 0`; the two verification
  snapshots happen after the render loop and are explicitly labelled.
- **What is not solved:** `routing_counters.hw_clusters_count` (triangles crossing the near
  plane or exceeding the 120 px SW extent are routed to `hw_cluster_queue`, which **no pass
  consumes**) — any such pixels are holes in this frame.

## 3. Honest remaining blockers (T-A gate NOT met)

1. **No visible main-view frame receipt.** This proof is headless: its PNGs come from explicit
   verification readbacks, not from a presented in-app view, and the task says not to call a
   test PNG a live view. The real consumers were read and not modified (outside write scope):
   editor `polyamour_model.rs` `render_3d_into_native_texture` closure is still empty, and the
   player `megawave_runtime.rs` plan is still stored but not consumed. Wiring
   `composite_into_view` into one of those is the next step.
2. **Still test-only `execute()` path**: the legacy `execute()` returns CPU vectors and
   allocates per call; `execute_on_device()` rebuilds the pipeline per call. The new persistent
   renderer is not yet called from any app.
3. **HW-routed triangles are never rasterized.** Near-plane-crossing and >120 px-extent
   triangles are set to `mode = 2` and appended to `hw_cluster_queue`; nothing consumes
   `hw_cluster_queue` / `hw_indirect_args`. Pick a camera that hides this, or implement the
   vertex-pulling HW fallback pass.
4. **No DAG, no streaming, no GPU culling, no skinning.** The work items are a flat static
   list (≤2048 items). `ClusterDagBuilder` / `ResidentClusterPool` remain unwired.
5. **1M-triangle gate impossible through the current cap:** 2048 work items × ≤128 tris =
   at most 262,144 triangles, and work-item count is not a triangle count.
6. **Fixed 7-material procedural shade**, no texture / normal / UV material binding, no
   MatSynth integration.
7. **No second-backend pass** (Metal only on this host); **no frame-time parity**; one
   new command encoder per frame is still created.
8. **Width must be a multiple of 64** for the aligned GPU texture copy; the compositor target
   must be non-sRGB.
9. The depth/coverage match against the uncompressed legacy control is measured and reported,
   but this is not yet the formal T-A tolerance gate (no main view, no payload agreement
   against a legacy visibility payload; the legacy pipeline has no compatible payload).

## 4. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_compressed_visbuf.rs` | + `HardwareCompressedVisBufRenderer`, composite WGSL, dispatch-count struct, uniform helpers, new GPU unit test |
| `crates/foreplay-player/src/bin/tessera_gpu_first_slice.rs` | new runnable proof binary |
| `docs/design/tessera-gpu-first-slice-v1/README.md` | this document |
| `docs/design/tessera-gpu-first-slice-v1/receipt.json` | run receipt (adapter / device / readback / coverage / depth) |
| `docs/design/tessera-gpu-first-slice-v1/*.png` | visbuf frame, composite view, legacy control, depth visualisation (verification readbacks, **not** a live view) |

Commands:

```sh
# changed-module tests (includes the new GPU-resident test)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-slice-target \
  cargo test -p foreplay-render --lib nanite_compressed_visbuf -- --nocapture

# proof binary
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-slice-target \
  cargo run -p foreplay-player --bin tessera_gpu_first_slice -- \
  --out docs/design/tessera-gpu-first-slice-v1 \
  --mesh crates/foreplay-player/src/bin/rainline/data/beech-2.glb \
  --width 1024 --height 576 --warmup-frames 4
```
