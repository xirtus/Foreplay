# Tessera G3p — real graphics `RenderPass` consumer for the mode-2 `hw_cluster_queue`

## Problem

`cs_compressed_sw_raster` routes a whole cluster to `hw_cluster_queue` when any triangle
crosses the near plane / clip `z < 0` or its screen extent exceeds
`SwRasterConfig::max_sw_raster_extent_px`, then writes no pixels for that cluster. G3j added a
compute fallback (`cs_compressed_hw_queue_fallback`) that consumes the queue, but it ray-tests
pixels in compute: no `RenderPass`, no `draw_indirect`, no vertex pulling, no hardware
clipping / depth test / top-left coverage.

This slice adds the real graphics consumer and keeps the compute fallback selectable as the
oracle.

## What changed (`crates/foreplay-render/src/nanite_compressed_visbuf.rs`)

### New mode selector

```rust
pub enum HwQueueConsumerMode { ComputeFallback, RenderPass }
```

`CompressedVisBufFrameOutput::hw_consumer` records which consumer produced a frame.
`CompressedVisBufFrameOutput::hw_fallback_dispatch` stays `[0, 0, 0]` for `RenderPass`
frames (the compute fallback was not dispatched); `hw_indirect_args` and
`hw_queue_counters` keep their existing meaning.

`HardwareCompressedVisBufDispatchCounts` gains
`hw_render_pass_indirect: bool`, `hw_render_pass_draw_indirect_calls: u32`
(`1` for RenderPass, `0` for the fallback) and `hw_fallback_indirect` is now `false` when
RenderPass is selected.

### The RenderPass consumer (`HwRenderPassState`, `COMPRESSED_HW_RENDER_PASS_WGSL`)

One graphics `RenderPass` per frame, appended to the SW raster WGSL module so it reuses the
exact compressed header / vertex word / index byte decode, deform, OMM predicate and payload
packing:

* **Vertex pulling, zero vertex buffers.** `vs_compressed_hw_cluster` uses
  `@builtin(instance_index)` as the `routing_buf.hw_cluster_queue[slot]` index and
  `@builtin(vertex_index)` as `tri_local * 3 + corner`, then pulls the vertex through
  `work_items -> cluster_headers -> packed_index_words -> packed_vertex_words` and
  `instances[].model` / `uniforms.view_proj`. (`DrawIndirectArgs.vertex_count` is
  `max_cluster_tris * 3`; `instance_count` is `min(hw_clusters_count, capacity)`.)
* **`draw_indirect` from the GPU-built `hw_indirect_args`.** `cs_finalize_hw_args` writes
  `GpuSwRoutingHeader::hw_indirect_args`; the 16 bytes are copied to a separate
  `INDIRECT`-usage buffer (`draw_indirect_buf`) and the pass calls
  `pass.draw_indirect(&draw_indirect_buf, 0)`. A separate buffer is required because one
  buffer cannot be both an indirect-argument source and a storage binding in the same pass.
* **Attachments.** Three `R32Uint` color attachments (`depth_bits`, `payload`,
  `work_item`) plus a `Depth32Float` depth attachment (cleared to 0.0, `depth_compare:
  Greater`, `depth_write_enabled`). The vertex shader writes `clip.z = w - z`, i.e.
  `ndc.z' = 1 - ndc.z`, so hardware reverse-Z matches the SW `1 - ndc.z` atomicMax
  convention. `fs_compressed_hw_cluster` stores
  `bitcast<u32>(@builtin(position).z)`, the payload and the work-item index and applies
  software OMM (barycentrics passed with `@interpolate(linear)`). Primitive: TriangleList,
  `cull_mode: Back`, zero vertex buffers.
* **Merge pass.** `cs_compressed_hw_render_pass_merge` (compute, 64 threads, one per pixel)
  folds the attachments into the existing `screen_depth_atomic` / `screen_payload_atomic` /
  `screen_work_item_atomic` storage buffers: hardware depth replaces SW when strictly larger;
  an equal depth keeps the SW value. It also fills the `hw_queue_counters` (`clusters_consumed`,
  `triangles_considered`, `triangles_rasterized = hw_triangles_count` (Triangles submitted to
  the vertex shader), `pixels_written`, `pixel_contests`). The shade pass and every readback
  are unchanged.
* **No new device feature.** The compute-raster bind group layout stays `COMPUTE`-only. The
  RenderPass pipeline gets its own read-only `VERTEX|FRAGMENT` layout for bindings 0..5 plus a
  one-binding read-only `HwQueueReadView` (same bytes as `GpuCompressedRoutingBuffer`, no
  atomics) at group(1) binding 0. This avoids requiring `VERTEX_WRITABLE_STORAGE` and
  `FRAGMENT_WRITABLE_STORAGE`. The merge pass uses the existing raster bind group plus a
  group(1) layout with the three `texture_2d<u32>` attachments (bindings 1..3).

### Selecting it (compute fallback remains the default)

```rust
let mut renderer = HardwareCompressedVisBufRenderer::new(device, w, h, &pool, &items, &instances)?;
renderer.enable_hw_render_pass(device);   // builds render + merge pipelines and attachments once
renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
renderer.disable_hw_render_pass();         // back to G3j compute fallback
renderer.hw_queue_consumer();              // -> HwQueueConsumerMode
```

and for the one-shot pipeline:

```rust
pipeline.execute_with_hw_consumer(..., HwQueueConsumerMode::RenderPass)?;
```

`HardwareCompressedVisBufPipeline::execute` and all the existing
`HardwareCompressedVisBufRenderer::new*` constructors still mean `ComputeFallback`, so no
existing caller/test changes behavior. GPU-driven renderers use the same `encode_frame`
branch (`enable_hw_render_pass` works for `new_gpu_driven*` too).

## Proof (`crates/foreplay-render/examples/tessera_hw_render_pass.rs`)

Same synthetic 256×192 scene as G3j (camera (0,0,4), fov 55°, near 1.0, far 100):

1. large left-half quad at z=-1 (2 triangles, screen extent 128×192 > 64 px SW limit),
2. near-plane triangle at right with one vertex at z=4.6 (behind the camera at z=4.0),
3. small off-centre SW control quad.

It renders through the G3p `RenderPass` consumer, the G3j compute fallback, and an all-SW
**software-split control** (same geometry clipped at the near plane and midpoint-subdivided
in world space until every triangle is ≤ 22.4 px, `hw_clusters_count == 0`), then records:

* wgpu-HAL creation counters before/after `HardwareCompressedVisBufRenderer::new`
  (compute renderer build) and before/after `enable_hw_render_pass(device)` (RenderPass
  resources), from `device.get_internal_counters().hal` (`wgpu` `counters` feature),
* the GPU-built `hw_indirect_args`, `draw_indirect` calls per frame, dispatch counts,
* a wgpu `Validation` error scope around build + enable + warmup + steady frames + readback
  (polled and popped: `None`),
* steady-state HAL counter delta across 3 `render()` frames after 10 warmup frames and a
  device poll (with `--steady-frames` / `--warmup-frames` overrides),
* persistent renderer vs one-shot `execute` / `execute_with_hw_consumer` equality,
* per-pixel coverage / depth / payload / work-item / colour comparisons of
  RenderPass vs compute fallback and RenderPass vs software-split control,
* PNGs: `render_pass_frame.png`, `compute_fallback_frame.png`,
  `software_split_control.png`, plus coverage diff maps.

### Run

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hw-renderpass-target \
  cargo run --release -p foreplay-render --example tessera_hw_render_pass -- \
    --out docs/design/tessera-hw-render-pass-v1
```

Actual receipt (`receipt.json`, Apple M5 / Metal, IntegratedGpu,
`is_hardware_accelerated_report: true`):

| metric | value |
|---|---|
| work items / source triangles | 3 / 5 |
| routing sw / hw clusters | 1 / 2 |
| routing sw / hw triangles | 2 / 3 |
| `hw_cluster_queue` | 2 (`[0, 2]`) |
| `hw_indirect_args` | `[384, 2, 0, 0]` |
| `draw_indirect` calls per frame | 1 (RenderPass) |
| `hw_fallback_dispatch` | `[0, 0, 0]` (RenderPass) / `[2, 1, 1]` (fallback) |
| RenderPass counters | consumed 2, considered 3, rasterized 3, pixels_written 26,190, contests 0 |
| compute fallback counters | consumed 2, considered 3, rasterized 3, pixels_written 26,190, contests 0 |
| covered pixels (RenderPass / fallback / split) | 27,060 / 27,060 / 27,054 of 49,152 (55.05 %) |
| RenderPass hw-owned pixels | 26,190 (0 invalid payloads, 0 bad work-item indices) |
| RenderPass vs compute fallback | both 27,060, only 0/0, mask IoU 1.000000, payload 27,060/27,060 equal, work-item index 27,060/27,060 equal, colour 27,060/27,060 exact, depth abs mean 3.30e-7 / max 5.96e-6, 870 depth-exact px |
| RenderPass vs software-split control | both 27,054, only-RP 6, only-split 0, IoU 0.999778, depth mean 5.21e-6 / max 1.68e-4, colour mean 2.77e-5 / max 1/255, 27,051/27,054 px exact |
| compute fallback vs software-split control | both 27,054, only-fallback 6, only-split 0, IoU 0.999778, depth mean 5.04e-6 |
| software-split control | 11 work items / 642 triangles, all SW, hw queue empty |
| RenderPass enable HAL delta | render_pipelines +1, compute_pipelines +1, shader_modules +1, textures +4, texture_views +8, buffers +2, bind_groups +5, bind_group_layouts +2, pipeline_layouts +2 |
| compute renderer build HAL delta (for reference) | render_pipelines +1, compute_pipelines +5, shader_modules +3, textures +1, buffers +28, bind_groups +9, bind_group_layouts +1, pipeline_layouts +3 |
| steady-state HAL delta | all zero (3 frames after 10 warmups + poll), `gpu_resource_allocations_in_steady_frames: 0` |
| steady CPU wall time | 0.34 ms per render() (CPU encode/submit only, not GPU time) |
| wgpu validation | 0 errors (Validation error scope returned `None`) |
| persistent == one-shot | compute fallback true; RenderPass true |

### Tests (all with `CARGO_TARGET_DIR=/tmp/foreplay-tessera-hw-renderpass-target`)

```sh
cargo check -p foreplay-render --lib
cargo check -p foreplay-render --example tessera_hw_render_pass
cargo test -p foreplay-render --lib nanite_compressed_visbuf::tests
    # 8 passed (7 pre-existing incl. G3j fallback test + new
    # compressed_visbuf_hw_render_pass_rasterizes_mode2_clusters)
cargo run --release -p foreplay-render --example tessera_hw_render_pass -- \
    --out docs/design/tessera-hw-render-pass-v1
```

The new unit test builds the mode-2 scene at camera near 0.1 with default `SwRasterConfig`
(near_eps 1e-4) and runs both `execute` (compute fallback) and
`execute_with_hw_consumer(RenderPass)`. It asserts routing / queue / indirect args agree,
queue consumption counters are filled, and compares masks/depth/payload/work-item indices
across both frames (measured: 27,426 both, fallback-only 1, RenderPass-only 0, IoU 0.999964,
depth mean 1.07e-7, payload 27,426/27,426 equal).

## Limits / blockers

* **Opt-in only.** The default constructors (`new`, `new_gpu_driven*`) and `execute()` still
  select the G3j compute fallback. `enable_hw_render_pass` / `execute_with_hw_consumer` switch
  to RenderPass. No editor / main-view wiring yet (that is G3s); `new_gpu_driven*` +
  `enable_hw_render_pass` is supported by the same `encode_frame` branch but was not run in
  this proof.
* **One backend / synthetic scene.** Apple M5 Metal, 256×192, 3 clusters, one frame; no
  196-cluster limb view rerun, no DAG / Tessera / editor / Continuum edits, no GPU timestamp or
  GPU frame-time measurement (steady CPU wall time is only the encode/submit time).
* **Boundary parity is a tolerance, not bit-exact.** RenderPass vs software-split control has
  the same 6 post-only pixels as the G3j compute fallback (both IoU 0.999778); depth differs by
  up to 1.68e-4 (quantized vertex positions), colour on 3 pixels by 1/255. RenderPass and the
  compute fallback agree with each other bit-for-bit in mask/payload/work-item/colour and
  within 6e-6 depth on this scene, but they are different rasterization models (hardware
  top-left vs per-pixel ray test).
* **Equal-depth tie.** Hardware depth compare is `Greater`, so an equal-depth tie keeps the
  already stored (SW) payload; the compute fallback's phase-1 re-store overwrites payload on
  equal depth. Not exercised by this scene.
* **Software OMM** is applied in the RenderPass fragment shader using linearly interpolated
  barycentrics + `discard`; it shares the same `eval_software_omm` predicate as the SW path
  and compute fallback, but no dedicated OMM scene was added in this proof, so that branch is
  not covered by new hardware evidence here.
* `hw_queue_counters.triangles_rasterized` is `hw_triangles_count` (triangles submitted to the
  vertex shader / hardware rasterizer) for the RenderPass consumer; the compute fallback's
  value counts triangles surviving its explicit clip/area test. Both are 3 in this scene.
* Earlier G3j proof/docs remain valid for the compute fallback; its `hw_fallback_dispatch`
  contract is unchanged when `ComputeFallback` is selected.
