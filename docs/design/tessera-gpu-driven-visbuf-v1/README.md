# Tessera G3n — first GPU-driven hierarchy selection → compressed VisBuf work-item connection (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave I **G3n** `tessera-gpu-driven-visbuf-v1`
**Status:** **GPU hierarchy culler → GPU work-item produce → indirect VisBuf raster** — the 1M
DAG's primary view and a 50-camera sweep match the CPU-bridge oracle with zero CPU-selected
ids uploaded. 10 compute dispatches/frame (4 hierarchy cull + 1 produce + 1 clear + 1 indirect
raster + 1 finalize + 1 indirect HW fallback + 1 shade), **16-frame steady window: 0 GPU
resource allocations, 0 selection readbacks**, CPU encode+submit median **0.9985 ms**.
No GPU frame-time claim.

Authoritative numbers are in [`receipt.json`](receipt.json) (SHA-256
`97790fa2c94a9e7e8b9cc748f8b10b444801a1509d4f630c6d0dff8a590b955a`). Source:
`crates/foreplay-render/src/nanite_compressed_visbuf.rs`,
`crates/foreplay-render/src/nanite_cluster_gpu.rs`, new proof
`crates/foreplay-render/examples/tessera_gpu_driven_visbuf.rs`.

## 1. What landed

### 1.1 GPU work-item produce kernel (`NANITE_VISBUF_WORK_ITEM_PRODUCE_WGSL`)

`cs_hierarchy_selection_to_visbuf_work_items` (workgroup size 64) reads the culler's
`GpuVisibleClusterDraw` array and atomic state on the **GPU**:

* `selected_count = cull_state[0]`, `overflow = cull_state[1]`;
* thread 0 writes the six-word produce/dispatch block
  `[dispatch_x, dispatch_y, dispatch_z, produced_count, selected_count, overflow]` —
  `[selected_count, 1, 1]` is consumed directly by `dispatch_workgroups_indirect`;
* thread `i < selected_count` maps `visible_draws[i]` → `GpuCompressedClusterWorkItem`:
  `instance_id = draw.instance_index`, `cluster_id = draw.cluster_index` (the identity pool
  makes the DAG cluster index the pool header index), all constant-page fields zero.

Nothing selected on the CPU is staged into the work-item buffer. The renderer allocates a
**zeroed capacity array** (`max_selected_draws` = 20,971 slots = 671,072 B); the only writer of
live entries is this produce pass. A readback before the first frame confirms all slots are
zero.

### 1.2 GPU-driven renderer API (`nanite_compressed_visbuf.rs`)

* `GpuHierarchyVisBufSource<'a> { visible_draws, cull_state, max_selected_draws }` — read-only
  selection view.
* `NaniteClusterHierarchyCullerGpu::visbuf_selection_source()` returns it from the culler's
  existing visible-record/state buffers (no copy).
* `HardwareCompressedVisBufRenderer::new_gpu_driven(device, width, height, pool, instances,
  source)` (+ `_with_composite_format`) — the constructor takes **no work-item slice**. It
  builds the produce pipeline/bind group, a 24 B produce/dispatch buffer, a 16 B produce
  uniform and the zeroed capacity work-item buffer.
* `encode_gpu_driven_frame(queue, &mut encoder, …)` records cull-frame-compatible produce →
  clear → **indirect** raster → finalize → HW fallback → shade into the caller's encoder, so
  the hierarchy cull and the visbuf frame can be **one submission**. `render_gpu_driven(…)` is
  the convenience single-frame submit.
* `HardwareCompressedVisBufDispatchCounts::raster_indirect` marks the indirect raster; the
  static `raster_workgroups` is now only the capacity grid (`[20971, 1, 1]`). Actual grid is
  GPU-produced.
* `read_back_gpu_driven_work_items(device, queue) -> GpuDrivenWorkItemReadback` — the
  **verification-only** readback of the six-word dispatch block + full work-item capacity. It is
  deliberately not on the draw path.
* The legacy `new(...work_items)` path is unchanged (`raster_indirect == false`); existing
  7 compressed-visbuf tests, 3 hierarchy tests and 10 tessera tests still pass.

The GPU selection is 1-D indirect: `max_selected_draws <= 65535` (this DAG: 20,971) is enforced
closed at construction. The produce dispatch itself is a static grid of
`ceil(capacity / 64) = 328` workgroups/frame with an early-out beyond the GPU selected count.

### 1.3 Identity-indexed pose (pool is geometry, not selection)

The culler's `GpuVisibleClusterDraw::cluster_index` is the original DAG cluster index, but the
G3i bridge compacted a selected cut into work-item order (`cluster_id == pool header`). To
consume GPU draws directly, the proof builds **one identity-indexed `PackedClusterPool` over all
20,971 DAG clusters** with
`TesseraDagVisBufSelection::from_dag_selection_with_options(&mesh, &[(0,0), (1,0), …], options)`
and ignores the returned CPU work-item list. This is a static geometry asset (headers + all LOD
vertex/index words), not a view selection:

| pool | value |
|---|---:|
| headers | 20,971 |
| vertex words (16 B/vertex, `HighPrecision16B`) | 9,148,200 |
| index words | 1,987,308 |
| indices / triangles | 7,946,250 / 2,648,750 |
| encode | `HighPrecision16B` + `GlobalGridSnap 2^-12 m`, max axis span 8.8756 m |
| compressed geometry / equivalent / ratio | 45,884,176 B / 141,563,400 B / **3.0852×** |
| pool build | 482.6 ms |

Compared with G3i's 16.1 MB LOD0-only pool this is 2.84× the geometry bytes because every LOD's
clusters are encoded; the CPU-bridge oracle compacts only the selected cut (4,096 clusters /
1,558,974 indices on the primary view) and exists only for the comparison. A GPU-driven renderer
requires `instances` ordered by culler instance index (single identity instance here).

## 2. Proof and verification (readback only)

The proof never feeds a CPU selection into the GPU-driven renderer. It reads back only to
**verify after the fact**:

1. Run the GPU cull (4 level dispatches) + GPU-driven visbuf frame (produce, indirect raster,
   shade) in one submission. Verification readbacks: cull state/visible draws, the produced work
   items + dispatch block, and the frame.
2. **Slot-for-slot mapping check:** for all selected `i`,
   `produced_work_items[i] == (visible_draws[i].instance_index, visible_draws[i].cluster_index,
   zero overrides)` and the pool header's triangle count equals `draw.index_count / 3`; dispatch
   args are `[selected_count, 1, 1]`; overflow is 0.
3. **CPU-bridge oracle:** take the verification-readback selected keys, sort, call
   `TesseraDagVisBufSelection::from_dag_selection_with_options` (compacted pool + work items),
   render through one-shot `HardwareCompressedVisBufPipeline::execute`, and compare frames.
4. **Canonical comparison:** GPU atomic slot order differs from sorted oracle order, so raw
   `payload` / `work_item_indices` differ (both false in the receipt — expected). Per-pixel
   **identity** is resolved through each path's own work-item array to
   `(source DAG cluster, instance, prim_id)`; that identity, depth bits and rgba8 must be
   bit-equal. `sw_clusters`/`sw_triangles`/culled-triangle counts must match; `sw_pixels_written`
   and `contested_pixels` are order-dependent atomic write stats and are reported, not required
   equal (they differ slightly: see below).

### 2.1 Measured — primary view (G3l view 18, 1024×576)

Camera: dist 58.041 m, fov 15°, err 1 px, near 50.4954, far 72.5508. Selected **4,096 clusters /
519,658 triangles** (by LOD `[2840, 200, 75, 981]`), visited 15,210. The GPU selection matches
the CPU hierarchy oracle; the GPU-bridge oracle emits 4,096 work items / 1,558,974 indices.

| check | result |
|---|---:|
| GPU-produced work items vs GPU visible records (slot for slot) | **4096 / 4096** |
| GPU-produced work items after steady loop | validated against fresh cull readback |
| raster indirect dispatch args | `[4096, 1, 1]` |
| covered pixels (GPU / oracle) | 114,396 / 114,396 (19.3949 %) |
| depth mismatch pixels | **0** |
| rgba8 mismatch pixels | **0** |
| resolved triangle-identity mismatch pixels | **0** |
| identity hash GPU / oracle (FNV-1a-64) | `0x365700ccda0f82f7` / same |
| depth hash GPU / oracle | `0xf82540e5c1c87093` / same |
| rgba8 hash GPU / oracle | `0x4bbdd0e26f5805f5` / same |
| sw clusters / sw triangles GPU vs oracle | 4096 / 519,658 both |
| culled triangles GPU vs oracle | 288,658 both |
| sw_pixels_written GPU / oracle | 114,430 / 114,444 (atomic write order) |
| contested_pixels GPU / oracle | 34 / 48 (atomic write order) |
| hw fallback dispatch | `[0, 0, 1]` (empty queue) |

**Three extra small sweep views** (`0`, `35`, `49`) rendered at 256×144 with the same 1024×576
cull viewport also match the CPU-bridge oracle with 0 depth/rgba8/identity mismatches: covered
24,947 / 84 / 162 px, identity hashes `0x71ba820b976dbc35`, `0x5a2e31aaf154a04b`,
`0xe0df0eec837a5c84`.

### 2.2 Measured — 50-camera sweep (raster 256×144, cull viewport 1024×576)

Same 50 camera specs as G3e/G3l. Culling uses the 1024×576 projection scale; rasterization is at
256×144 for speed. Verification readbacks compare each produced work list to the culler's
visible records slot for slot.

| check | result |
|---|---:|
| produced == selected visible records, slot for slot | **50 / 50** |
| selection mismatches / overflow | **0** / 0 |
| total selected clusters / triangles | 133,802 / 16,803,867 |
| selected per view min / max | 2 / 4,096 |
| view 18 selected / triangles / hash | 4,096 / 519,658 / `0x1bb9ae0965cb3d0e` |
| sweep hash (same definition as G3l) | **`0x0d3d3ad661c1ec44` == G3l** |
| sweep wall incl. verification readbacks | 223.2 ms (not GPU time) |

The sweep hash matching G3l exactly (same per-view sorted selection hash fold) confirms the GPU
cut is the same 50-view selection while every value now comes through the GPU produce path.

### 2.3 Dispatch / buffer ledger (per GPU-driven frame at 1024×576)

| item | value |
|---|---:|
| hierarchy cull dispatches / workgroups | 4 (LOD3→0) / 329 static |
| produce dispatch | 1 / **328** static workgroups (64 threads) |
| clear / shade | `[9216,1,1]` / `[128,72,1]` |
| raster | **1 indirect**, `dispatch_workgroups_indirect` args `[selected,1,1]` |
| finalize / HW fallback | `[1,1,1]` / 1 indirect (actual `[0,0,1]`) |
| total compute dispatches | **10** |
| copies | 1 buffer→buffer (HW args) + 1 buffer→texture |
| host uniform writes | 2,744 B / frame |

Buffers (owned, derived): culler 13 / 3,003,812 B (clusters, instances, DAG nodes, child
indices, frontier, visible draws 671,072 B, indirect draws, state 152 B, uniforms); GPU-driven
renderer derived **58,438,276 B** at 1024×576: identity geometry 45,884,176 B + instance 112 B +
four pixel targets + output texture (5×2,359,296 B) + routing 83,932 B + HW 64 B + uniforms
2,400 B + **work-item capacity 671,072 B** + produce dispatch 24 B + produce uniform 16 B. Two
renderers exist (primary + sweep, each copies the identity pool); the sweep renderer is 256×144.
The separate `creation_hal_deltas` in the receipt additionally include wgpu/Metal internal
allocations (HAL live-buffer delta 24 after culler vs the culler's owned 13; 92 at end); owned
ledgers are authoritative.

### 2.4 Steady state (16 measured frames after 3 warm-up, primary view, no readbacks in loop)

| counter | before→after delta |
|---|---:|
| buffers, textures, texture_views | 0, 0, 0 |
| bind_groups, bind_group_layouts | 0, 0 |
| render/compute pipelines, pipeline_layouts, shader_modules | 0, 0, 0, 0 |
| memory allocations / buffer_memory / texture_memory | 0, 0, 0 |
| command_encoders (transient handles) | +10 |
| GPU-resource delta sum | **0** |

CPU wall around encode+submit (cull + produce + clear + indirect raster + finalize + HW fallback
+ shade, one encoder/submit): **min 0.3325 ms, median 0.9985 ms, p95 3.2176 ms, max 3.4343 ms**
(16 samples). Submit-loop wall 22.1 ms; window wall including completion wait 27.8 ms. These are
**host wall times, not GPU frame time** (the persistent-query Metal timestamp path is known
unreliable — G4g; not attempted here). The steady loop does no selection readback; its last
frame + fresh cull readback were verified equal to the oracle (identity hash
`0x365700ccda0f82f7`) after the measured window.

## 3. Tests run

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpudriven-target`, 2026-12-22:

```sh
cargo test -p foreplay-render --lib nanite_compressed_visbuf::tests:: -- --test-threads=1
# 7 passed: includes new
#   compressed_visbuf_gpu_driven_selection_produces_work_items_and_matches_oracle
#   (2-draw stand-in cull buffers -> 2 work items, indirect [2,1,1], frame == CPU oracle;
#    zero-selection -> dispatch [0,1,1], empty frame, plus the existing 6 tests)
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::hierarchy_gpu_ -- --test-threads=1
# 3 passed
cargo test -p foreplay-render --lib tessera::tests -- --test-threads=1
# 10 passed
```

Proof (release):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpudriven-target \
  cargo run --release -p foreplay-render --example tessera_gpu_driven_visbuf -- \
  --out docs/design/tessera-gpu-driven-visbuf-v1
```

## 4. Limits / next steps (explicit)

1. **GPU frame time is not measured.** Only host encode+submit wall; no timestamp queries.
2. **Produce dispatch grid is static** (`ceil(max_selected_draws/64)`), with GPU early-out. The
   raster dispatch is genuinely GPU-count indirect; a GPU-computed produce grid is the next step
   (would need a compute-written indirect dispatch for produce too).
3. **1-D raster indirect limit 65,535 selected items** (fail-closed at construction). Multi-mesh
   / multi-instance DAGs exceeding that would need 2-D tiling.
4. **Identity pool encodes all DAG clusters** (45.9 MB here vs 16.1 MB for the LOD0-only G3i
   slice). A production path would need a per-cluster indirection/compaction scheme that does not
   depend on a CPU cut; this proof intentionally stops at the smallest real connection.
5. **Sweep uses 256×144 raster + 1024×576 cull viewport** for speed; full-frame oracle equality
   is proven on view 18 at 1024×576 plus views 0/35/49 at 256×144, not all 50 frames.
6. **Verification readbacks exist** (cull state/draws, produced work items, frame) and are what
   the equality checks are computed from; they are outside the timed draw path. This is not a
   zero-readback production loop nor main-view integration.
7. No Hi-Z in the hierarchy cull (G3l limitation unchanged), no multi-mesh traversal, one
   hardware adapter (Apple M5 / Metal), no browser validation.
8. `sw_pixels_written` / `contested_pixels` atomic write counters are order-dependent and differ
   slightly from the sorted-order oracle (final depth/rgba8/identity equal).
9. `nanite_compressed_visbuf.rs`'s legacy uploaded-work-item API is unchanged and remains the
   path for `execute()` / existing callers; only an explicit `new_gpu_driven` renderer opts in.

## 5. Files

| file | change |
|---|---|
| `crates/foreplay-render/src/nanite_compressed_visbuf.rs` | produce WGSL/kernel + uniform; `GpuHierarchyVisBufSource`; `new_gpu_driven` (+with_composite_format), shared `new_inner`; indirect raster in `encode_frame`; `encode_gpu_driven_frame` / `render_gpu_driven`; verification readback; `raster_indirect` flag; new unit test |
| `crates/foreplay-render/src/nanite_cluster_gpu.rs` | `NaniteClusterHierarchyCullerGpu::visbuf_selection_source()` only |
| `crates/foreplay-render/examples/tessera_gpu_driven_visbuf.rs` | **new** 1M proof: identity pool, GPU-driven primary + oracle, 50-view sweep, 3 extra oracle views, steady HAL/timing receipt; writes `receipt.json`, `receipt.sha256`, `gpu_driven_primary.png` |
| `docs/design/tessera-gpu-driven-visbuf-v1/README.md` | this document |
| `docs/design/tessera-gpu-driven-visbuf-v1/receipt.json` | measured receipt (`all_checks_pass: true`) |
| `docs/design/tessera-gpu-driven-visbuf-v1/receipt.sha256` | receipt digest |
| `docs/design/tessera-gpu-driven-visbuf-v1/gpu_driven_primary.png` | GPU-driven primary frame |

Not touched: `tessera.rs` bridge, `nanite_cluster_codec.rs`, editor/main-view code.
