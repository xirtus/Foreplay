# Tessera G3f work-item cap — caller-sized compressed VisBuf work lists (>2,048) (v1)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave F **G3f** `tessera-work-item-cap`
**Status:** **the fixed 2,048 compressed-work-item renderer cap is gone at proof level.** One
persistent `HardwareCompressedVisBufRenderer` dispatches a **3,072-item** compressed VisBuf cut
with raster grid `[3072, 1, 1]` and renders 1024×576. No caller-sized work list is truncated.
Not a DAG traversal, not a main-view, not a second backend.

The authoritative numbers are in [`receipt.json`](receipt.json). Everything below is a summary of
that run.

## 1. What changed

### `crates/foreplay-render/src/nanite_compressed_visbuf.rs`

**The blocker.** The packed 32-bit VisBuffer payload stores
`(instance_id[14] | meshlet_slot[12] | prim_id[6])`, and `meshlet_slot = (work_item_idx << 1) |
tri_half`. With 128 triangles per cluster and 64 per half, the 12-bit field can name only
2,048 work items before it wraps mod 4,096. The old `execute()` / `new()` guards rejected
anything above 2,048, so a 7,923-cluster LOD0 cut could not be represented at all.

**What was added.**

* A **32-bit depth-resolved work-item index buffer** (`screen_work_item_atomic` in
  `cs_compressed_sw_raster`, new binding 9; read as `screen_work_item_ro` by
  `cs_compressed_visbuf_shade`, binding 10).
  * `cs_clear` fills it with `0xFFFFFFFF` (background).
  * The rasterizer writes the **full** `work_item_idx` (not the masked 12-bit slot) wherever it
    already commits a winning depth+payload (the first-write branch and the tie-breaking phase).
  * The shade pass now reads `let work_item_idx = screen_work_item_ro[pixel_idx];` instead of
    `meshlet_slot >> 1`. The payload's low `meshlet_slot` bit still selects the 64-triangle
    half, so existing payload bit layout and existing in-cap outputs are unchanged.
* **`CompressedVisBufFrameOutput::work_item_indices: Vec<u32>`** — per-pixel authoritative item
  index, `u32::MAX` for background. Populated by the `execute()` path and by the verification-only
  `read_back_frame()`; the draw path `render()` never reads it back.
* **The 2,048 rejection is removed** from both `HardwareCompressedVisBufPipeline::execute` and
  `HardwareCompressedVisBufRenderer::new` / `new_with_composite_format`. The only guard left is
  `max_work_items_for_device(device)`: the minimum of the **65,535 × 65,535 workgroup dispatch
  grid** (`MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE = 4,294,836,225`), the 32 B `work_items` binding
  size, the `4 B × items + 48 B` routing binding size, and the device `max_buffer_size`. Work
  lists above that are rejected, never truncated.
* **Constants:** new `LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD = 2048`,
  `MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE`, and `MAX_COMPRESSED_WORK_ITEMS` is kept with the same
  2048 value as a **legacy alias** (documented as "no longer a limit enforced by the renderer")
  so existing callers, including the foreplay-editor view guard, keep compiling and its test
  keeps passing.
* Dynamic sizing already existed for the dispatch (`dispatch_x = min(count, 65535)`, Y tiles
  `ceil(count / dispatch_x)`), the work-item buffer, the routing/HW queue buffer and
  `hw_capacity`; none of these are capped at 2,048 any more. Buffer sizes/limits for the proof
  are recorded below.

**The cost, stated plainly:** one extra `u32` per pixel GPU storage buffer plus one atomic store
per winning pixel. At 1024×576 that is **2,359,296 B** for the work-item index buffer (the
depth / payload / rgba8 buffers are the same size each). The pool's `vram_stats` still report
`uncompressed_vertex_buffer_bytes = 0`.

### `crates/foreplay-render/Cargo.toml`

`[dev-dependencies] wgpu = { workspace = true, features = ["counters"] }` — enables wgpu-hal's
live internal counters for examples/tests only, so the proof can measure
`device.get_internal_counters().hal` before/after 32 steady-state `render()` frames.

### `crates/foreplay-render/examples/tessera_work_item_cap.rs` — new runnable proof

Deterministic **96 × 32 = 3,072** tiny independent clusters (quad at each grid cell; 2 triangles
each → 6,144 triangles / 12,288 vertices) laid out over a perspective camera so the grid exactly
fills 1024×576. Each item gets a per-item constant-normal tilt and a cycling constant material
so a wrong work-item index would also show as a colour difference. One instance (identity model).

It then: builds one persistent `HardwareCompressedVisBufRenderer`; records dispatch and dynamic
buffer sizes; runs 3 warm-up + 32 measured GPU-only `render()` frames while snapshotting the live
wgpu-HAL counters; takes two verification-only readbacks and validates every covered pixel's
`work_item_indices` against the pixel-centre grid cell; renders a **legacy-at-cap control**
(work items `[1024, 3072)` = exactly 2,048 items) and compares the overlap bit-for-bit; runs the
same 3,072-item list through `HardwareCompressedVisBufPipeline::execute` and compares it with
the persistent path; writes `receipt.json` and `visbuf_3072_item_frame.png`.

### Unit test

`nanite_compressed_visbuf::tests::compressed_visbuf_work_items_above_legacy_2048_cap_render_and_resolve`
— a 64 × 48 = 3,072-item grid at 512×288: asserts `work_item_count == 3072`,
`raster_workgroups == [3072, 1, 1]`, > 75 % coverage, every covered pixel's work-item index <
3,072 and equal to the owning grid cell, > 0 pixels owned by index ≥ 2,048, routing counters
3,072 clusters / 0 HW / 6,144 triangles, bit-identical repeat frame **including
`work_item_indices`**, and bit-identical `execute()` vs persistent `render()`.

## 2. Measured result (run 2026-12-21; `receipt.json` is authoritative)

**Run command** (isolated target dir):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-cap-target \
  cargo run --release -p foreplay-render --example tessera_work_item_cap -- \
  --out docs/design/tessera-work-item-cap-v1
```

* **Adapter:** `Apple M5`, Metal, `IntegratedGpu`, `is_hardware_accelerated_report = true`
  (proof refuses `DeviceType::Cpu`).
* **Workload:** 3,072 work items (1.5× the legacy 2,048 alias), 6,144 triangles, 12,288
  vertices, 1 instance. Pool: 368,640 B compressed geometry vs 663,552 B equivalent
  uncompressed (1.80×; these are 2-triangle clusters, so this is not a compression claim).
  One-time renderer build 670.3 ms (includes pipeline compilation; not steady-state).
* **Dispatch actually issued** by `render()`:
  * clear `[9216, 1, 1]`, **raster `[3072, 1, 1]`**, finalize `[1, 1, 1]`,
    shade `[128, 72, 1]`, composite 3 vertices / 1 instance.
* **Frame (1024×576 = 589,824 px):**
  * covered **589,824 / 589,824 (100.00 %)**, sky 0;
  * routing counters: `sw_clusters_count = 3072`, `hw_clusters_count = 0`,
    `sw_triangles_count = 6144`, `hw_triangles_count = 0`, `sw_pixels_written = 589,824`,
    `culled_triangles_count = 0`, `contested_pixels_count = 0`, `hw_queue_overflow_count = 0`;
  * `work_item_indices`: **393,210 px from items < 2,048 and 196,614 px from items ≥ 2,048**;
    invalid = 0, covered-without-index = 0, background-with-index = 0;
    **grid-cell mismatches = 0**; **3,072 distinct work items** own covered pixels;
  * payload sanity: invalid payload pixels = 0, and for every covered pixel the legacy payload
    `meshlet_slot >> 1` equals `work_item_index & 0x7FF` (the old field aliases by 2,048, as
    documented);
  * two consecutive frames are bit-identical in `rgba8`, depth, payloads and
    `work_item_indices`.
* **Steady-state GPU allocations = 0** (live wgpu-HAL counters across the 32 measured frames,
  after warm-up):

  | counter | before | after | Δ |
  |---|---|---:|---:|
  | buffers | 16 | 16 | **0** |
  | textures | 1 | 1 | **0** |
  | texture_views | 1 | 1 | **0** |
  | bind_groups | 6 | 6 | **0** |
  | bind_group_layouts | 18 | 18 | **0** |
  | render_pipelines | 4 | 4 | **0** |
  | compute_pipelines | 9 | 9 | **0** |
  | pipeline_layouts | 11 | 11 | **0** |
  | shader_modules | 11 | 11 | **0** |
  | command_encoders | 7 | 29 | +22 (per-frame transient encoder handles; reported, excluded) |
  | memory_allocations / buffer_memory / texture_memory | 0 | 0 | 0 (not reported by this Metal counter set) |

  Sum of GPU resource counters (buffers, textures, views, bind groups, layouts, pipelines, shader
  modules, memory allocations) = **0**. CPU submit wall clock (not GPU time): min 0.0737 ms,
  median 0.4935 ms, p95 2.8444 ms, max 5.9259 ms.
* **Legacy-at-cap control:** a second persistent renderer over work items `[1024, 3072)` (exactly
  2,048 items, raster `[2048, 1, 1]`, its own allowed max) covers 393,210 px. On all 393,210
  overlap pixels: `rgba8` mismatches **0**, depth mismatches **0**, work-item-index offset
  mismatches **0** (full index = control index + 1,024). The remaining 196,614 full-frame
  covered pixels are exactly the first 1,024-item region. So the ≥ 2,048 items shade the same as
  an independent in-cap render.
* **`execute()` vs persistent `render()`:** bit-identical in `rgba8`, `depth_bits`, `payloads`,
  `work_item_indices` for the full 3,072-item list.
* **Dynamic buffer sizes (this run):** work items 98,304 B (3,072 × 32 B), routing/HW queue
  12,336 B (48 + 3,072 × 4 B), work-item index 2,359,296 B, and depth/payload/rgba8/output
  texture 2,359,296 B each.
* **Limits like max buffer size (reported by the device this run):**
  `max_storage_buffer_binding_size = 1,073,741,824 B`, `max_buffer_size = 2,147,483,648 B`;
  work items bound by the 32 B storage binding = 33,554,432, routing binding = 268,435,444,
  buffer size = 67,108,864, dispatch grid = 4,294,836,225 → **effective upper bound
  33,554,432 work items** on this adapter (the `max_work_items_for_device` guard uses this
  minimum). 3,072 is far below it; the point of the slice is that the limit is caller-sized and
  adapter-derived, not a fixed 2,048.

## 3. Honest limits

1. **Flat list, not a DAG traversal.** This slice lifts the renderer cap only; it does not touch
   `tessera.rs` / the DAG builder / hierarchical culling. The 3,072 work items are an
   independent procedural grid, not a GPU-selected LOD cut; G3e is a separate item.
2. **The editor still enforces 2,048 at its own call site.**
   `foreplay-editor/src/tessera_view.rs` has its own `work_items.len() > MAX_COMPRESSED_WORK_ITEMS`
   guard and a test asserting rejection; it was left untouched in this slice. The legacy
   `MAX_COMPRESSED_WORK_ITEMS` alias keeps it compiling, but the main-view path still rejects
   > 2,048 items until that caller guard is removed.
3. **The 12-bit payload field keeps its old bits.** For work-item indices ≥ 2,048 the packed
   payload's `meshlet_slot` is only the low 12 bits of `(work_item_idx << 1) | tri_half`
   (its low bit is still the triangle half). Any external consumer that decodes a work-item
   index from the payload must instead read `work_item_indices` (this applies to the
   `read_back_frame` output; the shade pass itself already uses the new buffer). The payload's
   14-bit `instance_id` field also still limits addressable instances to 16,384.
4. **Cost:** one additional 4 B/pixel storage buffer and one extra atomic store per winning
   pixel; `work_item_indices` is copied back only in verification readbacks.
5. **No GPU frame time.** `submit_ms` is CPU wall clock around `render()`.
   `command_encoders` live count changed by +22 over 32 frames (transient per-frame encoder
   handles reported separately; not a buffer/bind-group/pipeline allocation).
   The Metal HAL counter set reports 0 for the memory byte/allocation counters.
6. **Single backend** (this host's adapter), no streaming / skinning / authored-asset material
   binding, no live main-view. The 128-triangles-per-cluster limit (`SW_RASTER_MAX_CLUSTER_TRIS`)
   is unchanged.
7. The `wgpu` `counters` feature is enabled only through the foreplay-render dev-dependency for
   examples/tests; it does not change the library's normal dependency features.

## 4. Tests run

All with `CARGO_TARGET_DIR=/tmp/foreplay-tessera-cap-target`:

```sh
cargo test -p foreplay-render --lib nanite_compressed_visbuf::tests -- --test-threads=1
    # 5 passed (4 existing + new >2048 work-item test)
```

Also run in this slice:

```sh
cargo check -p foreplay-render --example tessera_work_item_cap --tests
CARGO_TARGET_DIR=/tmp/foreplay-tessera-cap-target \
  cargo run --release -p foreplay-render --example tessera_work_item_cap -- \
  --out docs/design/tessera-work-item-cap-v1
```

## 5. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_compressed_visbuf.rs` | depth-resolved work-item index buffer + payload/shade plumbing, cap removal, `work_item_indices` output field, legacy-alias constants, `max_work_items_for_device`, new > 2,048 unit test |
| `crates/foreplay-render/Cargo.toml` | `[dev-dependencies] wgpu` enables the `counters` feature for the proof's steady-state measurement |
| `crates/foreplay-render/examples/tessera_work_item_cap.rs` | new runnable proof (3,072-item grid → dispatch/coverage/steady-state/control receipt) |
| `docs/design/tessera-work-item-cap-v1/README.md` | this document |
| `docs/design/tessera-work-item-cap-v1/receipt.json` | measured run receipt |
| `docs/design/tessera-work-item-cap-v1/visbuf_3072_item_frame.png` | verification readback frame (not a live view) |
| `docs/design/tessera-work-item-cap-v1/receipt.sha256` | hashes of receipt + PNG |

SHA-256 in [`receipt.sha256`](receipt.sha256).
