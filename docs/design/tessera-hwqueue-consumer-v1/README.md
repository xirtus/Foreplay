# Tessera G3j — mode-2 `hw_cluster_queue` fallback consumer (first slice)

## Problem (from Wave H / DAG-first-slice README)

`cs_compressed_sw_raster` routes a **whole cluster** to `hw_cluster_queue` when any triangle
crosses the near plane / clip `z < 0` or its screen extent exceeds
`SwRasterConfig::max_sw_raster_extent_px`, then writes **no pixels** for that cluster.
`hw_cluster_queue` and `hw_indirect_args` had no consumer: frames with
`hw_clusters_count > 0` (e.g. the off-centre limb view with 196 routed clusters) silently lost
all those triangles.

This slice adds the first real consumer: a compute fallback pass dispatched indirectly from the
GPU-built queue length. It is not a hardware `RenderPass` / vertex-pulling raster draw (see
Limits).

## What changed (`crates/foreplay-render/src/nanite_compressed_visbuf.rs`)

* New `cs_compressed_hw_queue_fallback` WGSL compute entry in the raster bind group. The pass is
  dispatched with `dispatch_workgroups_indirect` using a new `hw_dispatch_args` buffer that
  `cs_finalize_hw_args` fills from `min(hw_clusters_count, hw_queue_capacity)`
  (`x = min(active, 65535), y = ceil(active / 65535), z = 1`); empty queues dispatch 0 workgroups.
  * One 64-thread workgroup per queued slot; reads `routing_buf.hw_cluster_queue[slot]` on the GPU.
  * Handles **all triangles of a consumed cluster**, not just the triangle that voted mode 2.
  * Clips each triangle in homogeneous clip space (`w >= near_eps`, `z >= 0`, `z <= w`), rejects
    screen-space backfaces, and covers pixels by ray-casting from the near-plane point through
    each pixel centre (Möller–Trumbore); depth is `1 - ndc.z`, written through the same
    `atomicMax` reverse-Z + two-phase payload store as the SW path (payload, work-item index,
    Software-OMM mask supported).
  * New 32-byte `CompressedVisBufHwQueueCounters` storage buffer (`clusters_consumed`,
    `triangles_considered`, `triangles_rasterized`, `pixels_written`, `pixel_contests`) and output
    field `CompressedVisBufFrameOutput::hw_queue_counters`; new
    `CompressedVisBufFrameOutput::hw_fallback_dispatch` (actual indirect grid read back).
* `GpuCompressedShadeUniforms::viewport_light_counts.w` now carries `near_eps.to_bits()`. The
  shade pass detects a triangle that crossed the near plane (`min(cp.w) <= near_eps` or
  `min(cp.z) < 0`) and recomputes barycentrics from the view ray with the same Möller–Trumbore
  test; screen-space barycentrics are invalid for those triangles. In-front/oversized triangles
  keep the old shade path.
* `cs_finalize_hw_args` also writes the dispatch-args grid. `hw_dispatch_args` is a read-write
  storage binding for finalize; a 16-byte copy into a separate `INDIRECT`-only buffer avoids the
  wgpu usage-scope conflict between `STORAGE_READ_WRITE` and `INDIRECT`.
* Persistent `HardwareCompressedVisBufRenderer` zeroes the fallback counters per frame, records
  the indirect pass in `encode_frame`, and reads back the new buffers in `read_back_frame`.
  `HardwareCompressedVisBufDispatchCounts` gains `hw_fallback_indirect: bool` (the actual grid is
  GPU-derived and reported as `hw_fallback_dispatch` after readback).
* New regression test
  `nanite_compressed_visbuf::tests::compressed_visbuf_hw_queue_fallback_rasterizes_mode2_clusters`:
  2-triangle large quad (mode 2 by extent) + near-plane-crossing triangle (one vertex behind the
  camera, mode 2 by w) + small SW quad. Asserts routing (sw 1 / hw 2), queue `[0, 2]`, dispatch
  `[2, 1, 1]`, 26,190 hw-owned pixels, and zero queue overflow.

## Proof (`crates/foreplay-render/examples/tessera_hwqueue_consumer.rs`)

Same synthetic scene at **256×192**, camera (0,0,4) fov 55°, near 1.0, far 100: large left-half
quad, near-plane triangle (vertex z=4.6 behind the camera), small off-centre SW quad. The
fallback frame is compared apples-to-apples against:

* **pre-consumer baseline** — same scene/camera with the two mode-2 work items dropped (what the
  old route → skip behaviour produced); and
* **software-split control** — the same geometry clipped at the near plane and midpoint-subdivided
  in world space until every triangle is ≤22.4 px (`hw_clusters_count == 0`), rendered through the
  same shaders/camera/size.

Run (isolated target dir):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hwqueue-target \
  cargo run --release -p foreplay-render --example tessera_hwqueue_consumer -- \
    --out docs/design/tessera-hwqueue-consumer-v1
```

Actual receipt (`receipt.json`, Apple M5 / Metal, `is_hardware_accelerated_report: true`):

| metric | value |
|---|---|
| work items / source triangles | 3 / 5 |
| routing sw / hw clusters | 1 / 2 |
| routing sw / hw triangles | 2 / 3 |
| `hw_cluster_queue_len` | 2 (`[0, 2]`) |
| `hw_indirect_args` | `[384, 2, 0, 0]` |
| `hw_fallback_dispatch` (actual, indirect) | `[2, 1, 1]` |
| fallback counters | consumed 2, considered 3, rasterized 3, pixels_written 26,190, contests 0 |
| covered before (pre-consumer baseline) | 870 px |
| covered after | 27,060 px (55.05 % of 49,152) |
| hw-owned covered pixels | 26,190 (all non-black, 0 invalid payloads, 0 bad indices) |
| sw-owned covered pixels | 870 |
| after/before coverage factor | 31.1× |
| persistent renderer == one-shot `execute` | true |
| post vs software-split control | both 27,054, only-post 6, only-split 0, mask IoU 0.999778 |
| depth abs mean / max (both pixels) | 5.04e-6 / 1.62e-4 |
| colour mean abs/channel / max | 0.000028 / 1/255; 27,051/27,054 pixels exactly equal |

PNGs: `visbuf_frame.png`, `pre_consumer_baseline.png`, `software_split_control.png`,
`coverage_diff_post_vs_software_split.png` (grey both, red post-only, blue split-only).

## Tests run (all with `CARGO_TARGET_DIR=/tmp/foreplay-tessera-hwqueue-target`)

```sh
cargo check -p foreplay-render --lib
cargo test -p foreplay-render --lib nanite_compressed_visbuf::tests
    # 6 passed after the new mode-2 fallback test; 5 pre-existing tests unchanged
cargo build --release -p foreplay-render --example tessera_hwqueue_consumer
cargo run --release -p foreplay-render --example tessera_hwqueue_consumer -- --out docs/design/tessera-hwqueue-consumer-v1
```

## Limits / blockers

* **This is a compute fallback consumer, not a hardware raster pass.** No `RenderPass`,
  `draw_indirect`, vertex-pulling hardware pipeline or GPU timestamp was added. A real
  hardware-raster consumer remains open. The Wave H closure wording ("real hardware pass/dispatch
  with measured coverage; or exact blocker") is met at the dispatch/coverage level only.
* Coverage is a per-pixel-centre ray test, so it matches the SW top-left-rule control to IoU
  0.999778 (6 post-only pixels) and not bit-for-bit. Depth is equal within 1.6e-4 (quantized
  vertex positions); colour differs on 3 pixels by 1/255.
* Only whole-cluster routing is handled as before: `hw_triangles_count` is all triangles of a
  routed cluster, and the fallback rasterizes all of them.
* The SW-split control uses `near_eps = 1e-6` so its near-plane-clipped vertices (which sit at the
  control's near plane) do not get routed again; geometry is otherwise the same clipped source.
* Single backend (Apple M5 Metal), synthetic triangles only, no DAG/tessera/editor/Continuum edits,
  no GPU frame-time measurement, no earlier 196-cluster limb-view rerun in this slice.
