# Tessera G3i — the full LOD0 cut (7,923 clusters / 1,006,560 triangles) through the compressed VisBuf renderer (v1)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave G **G3i** `tessera-million-draw-slice-v1`
**Status:** **the complete 1,006,560-triangle LOD0 leaf level (7,923 clusters) is drawn in one frame
through one persistent `HardwareCompressedVisBufRenderer` at 1024×576** — raster dispatch
`[7923, 1, 1]`, 7,923 SW-routed clusters / 1,006,560 SW triangles, 399,234 covered pixels
(67.69 %), **0 interior holes** (G3h shared-grid encoding: `HighPrecision16B` + `GlobalGridSnap`
step `2^-12 m`), **all 399,234 covered pixels owned by work items ≥ 2,048**. Not a main view,
no GPU hierarchical traversal, no GPU frame time.

Authoritative numbers are in [`receipt.json`](receipt.json). The proof is
`examples/tessera_million_draw_slice.rs` (new); it calls the G3h
`TesseraDagVisBufSelection::from_dag_selection_with_options` bridge with
`ClusterVertexProfile::HighPrecision16B` and
`global_grid_snap: Some(GlobalGridSnap::power_of_two(-12))`.

## 1. What landed

### 1.1 New proof — `crates/foreplay-render/examples/tessera_million_draw_slice.rs`

One release run:

1. builds the same deterministic 700×720 displaced-sphere mesh G3e used (1,006,560 triangles,
   505,421 vertices) and the **complete** `ClusterDagBuilder` hierarchy (20,971 clusters),
   validated with `ClusteredMesh::validate_cluster_dag()`;
2. selects **every LOD0 leaf cluster** — all 7,923, no frustum / backface / LOD selection — and
   encodes them with `TesseraDagVisBufSelection::from_dag_selection_with_options` using the G3h
   hole-fix options (`HighPrecision16B`, shared `GlobalGridSnap::power_of_two(-12)`) into 7,923
   compressed VisBuf work items (`index_count = 3,019,680` = 1,006,560 triangles); asserts the
   bridge's work-item count, per-item pool header triangle count, per-LOD histogram, index total
   and no ancestor-overlap, and asserts the max LOD0 cluster axis span fits 16-16-16
   (36,355 ≤ 65,535 grid cells at step 2^-12 m);
3. creates one persistent `HardwareCompressedVisBufRenderer` over that list, asserts the raster
   dispatch is `[7923, 1, 1]`, submits 3 warm-up + 16 measured GPU-only `render()` frames while
   reading the live wgpu-HAL counters before/after the measured window, then takes two
   verification-only `read_back_frame` snapshots (bit-identical);
4. validates every pixel's authoritative `work_item_indices` entry (in range, covered → index,
   background → `u32::MAX`, count of pixels from items `< 2048` vs `>= 2048`), checks the
   payload's legacy 12-bit alias (`meshlet_slot >> 1 == index & 0x7FF`, instance 0), checks the
   routing counters against the cut, and records hashes (FNV-1a 64) of all four frame buffers;
5. renders the legacy uncompressed `UnifiedSceneRenderer` full-LOD0 mesh from the same camera
   (hardware GPU) as coverage / depth control and classifies the interior holes by legacy
   coverage; writes `visbuf_lod0_frame.png`, `legacy_control.png`, `coverage_diff.png`.

The proof adds one new public helper: `nanite_compressed_visbuf::max_work_items_for_device`
(previously private) is now `pub`, documented as the same adapter-derived bound the renderer and
`execute()` enforce. No shader or renderer behaviour changed in this slice.

### 1.2 Editor guard unfixed from the legacy 2,048 limit

* `crates/foreplay-editor/src/tessera_view.rs`
  * `TesseraVisBufScene::from_draw_items_with_work_item_limit(items, max_work_items)` — explicit
    caller-chosen limit (clamped to `MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE`), fails closed, never
    truncates.
  * `from_draw_items` now delegates with `MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE` instead of the legacy
    `MAX_COMPRESSED_WORK_ITEMS` (2,048). Its doc comment no longer claims a fixed 2,048 cap.
* `crates/foreplay-editor/src/tabs/viewport_3d.rs` — at the scene rebuild call site passes
  `max_work_items_for_device(device.device())` (the adapter's actual capacity, the same bound the
  renderer enforces). `TesseraVisBufViewState::new` still relies on the renderer's own check.
* Tests in `tessera_view.rs`:
  * `empty_scenes_fail_closed_instead_of_dropping_geometry` (old cap assertion removed);
  * `work_item_guard_accepts_more_than_the_legacy_2048_payload_width` — a 2,056-item scene is
    accepted by `from_draw_items`; an explicit 2,048 limit still rejects it;
  * `view_state_dispatches_more_than_2048_work_items` (hardware adapter) — builds the persistent
    editor view state over 2,056 single-triangle clusters, asserts
    `raster_workgroups == [2056, 1, 1]`, renders one frame, verifies `sw_clusters_count == 2056`
    and that covered ↔ `work_item_indices != u32::MAX` agree.
* `crates/foreplay-render/src/tessera.rs` — doc comment only: the bridge caller should check
  `max_work_items_for_device` (the legacy alias is only a payload-width constant).

## 2. Measured result (2026-12-21; `receipt.json` authoritative)

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-million-target \
  cargo run --release -p foreplay-render --example tessera_million_draw_slice -- \
  --out docs/design/tessera-million-draw-slice-v1
```

Adapter: **Apple M5 / Metal / IntegratedGpu**, `is_hardware_accelerated_report = true`; the proof
refuses `DeviceType::Cpu`. Command recorded in the receipt uses the defaults (1024×576,
warm-up 3, steady 16).

### 2.1 Mesh + validated DAG

| quantity | value |
|---|---:|
| source triangles / vertices | **1,006,560 / 505,421** |
| LOD cluster counts | `[7923, 4647, 4276, 4125]` |
| LOD triangle counts | `[1006560, 585608, 537980, 518602]` |
| DAG clusters / edges / roots / leaves | 20,971 / 16,846 / 4,125 / 7,923 |
| roots_by_lod / leaves_by_lod | `[0,0,0,4125]` / `[7923,0,0,0]` |
| builder / bridge / renderer build | 6,457.1 ms / 158.7 ms / 403.2 ms |

`validate_cluster_dag()` Ok; build diagnostics: pass-through parents 9,980 of 16,846 links
(unchanged from G3e — this slice does not touch the hierarchy).

### 2.2 The LOD0 cut + bridge

* **7,923 work items** = every LOD0 leaf cluster of the validated DAG (all LOD levels are 0;
  ancestor-overlap violations 0, parentless selected clusters 0).
* **3,019,680 indices = 1,006,560 triangles** — equals the LOD0 triangle count and the sum of
  the 7,923 pool header triangle counts.
* `clusters_per_lod = [7923, 0, 0, 0]`; 7,923 pool headers, **3,154,012 vertex words**
  (4 words = 16 B per vertex under `HighPrecision16B`), 755,028 index words.
* Encoding block: `profile = HighPrecision16B` (16-16-16 position), `global_grid_snap_exponent
  = -12` (step 0.000244140625 m), one shared world grid for all 7,923 clusters; max LOD0 cluster
  axis span **8.875626 m = 36,355 grid cells** ≤ the 16-16-16 limit 65,535 (so the exact same
  G3h option applies unchanged to this full-level cut; asserted in the proof).
* 3.87× above the legacy 2,048-item payload width (2,048 → 7,923).

### 2.3 Frame: dispatch, routing, coverage, per-pixel validation

**Dispatch** (from `renderer.dispatch_counts()`, also asserted before submitting):

| pass | workgroups / verts |
|---|---|
| clear | `[9216, 1, 1]` |
| **raster** | **`[7923, 1, 1]`** |
| finalize | `[1, 1, 1]` |
| shade | `[128, 72, 1]` |
| composite | 3 vertices / 1 instance |

**Routing counters** (verification readback):

| counter | value |
|---|---:|
| `sw_clusters_count` | **7,923** |
| `hw_clusters_count` | **0** |
| `sw_triangles_count` | **1,006,560** |
| `hw_triangles_count` | 0 |
| `sw_pixels_written` | 399,234 |
| `culled_triangles_count` | 868,291 |
| `contested_pixels_count` | 0 |
| `hw_queue_overflow_count` | 0 |
| `hw_cluster_queue_len` | 0 (HW indirect args `[384, 0, 0, 0]`) |

**Frame 1024×576 = 589,824 px:**

* covered **399,234 / 589,824 = 67.6870 %**, sky 190,590, **interior holes 0**;
* `work_item_indices`: invalid 0, covered-without-index 0, background-with-index 0,
  **pixels from work items < 2,048 = 0**, **pixels from work items ≥ 2,048 = 399,234**;
  1,219 distinct work items own covered pixels; max index seen 7,922;
* payload: invalid payload pixels 0, legacy alias mismatches 0 (every covered pixel decodes to
  instance 0 and `meshlet_slot >> 1 == work_item_index & 0x7FF` — i.e. the old field aliases
  mod 2,048, the 32-bit index buffer is the authoritative index);
* **two consecutive readbacks bit-identical** in `rgba8`, `depth_bits`, `payloads` and
  `work_item_indices`; FNV-1a 64:
  `rgba8 0x521f2a4c3edf4edc`, `depth_bits 0x61fba3daa5ebb508`,
  `payloads 0x1813630ecf12308a`, `work_item_indices 0x776a9f4fd94c68ae`;
* the generated `visbuf_lod0_frame.png` and `coverage_diff.png` are **byte-identical** (SHA-256)
  to the G3h fixed-grid-snap 1,460-cluster outputs
  (`visbuf_fixed_grid_snap.png` = `7f94424f…`, `coverage_diff_fixed_grid_snap.png` =
  `a4c2e1fa…`); `legacy_control.png` is unchanged (`1dceb608…`). The G3h grid-snap fix therefore
  gives the same fixed image from the full 7,923-cluster LOD0 cut and from the 1,460-cluster
  hierarchy cut;
* VRAM stats: compressed geometry **16,143,232 B** vs equivalent uncompressed 49,926,864 B
  (**3.0927×**), `uncompressed_vertex_buffer_bytes = 0`. (Before the G3h re-encode: 12,989,220 B
  and 3.8437× with `Full12B` 3 words/vertex; the shared-grid 16-16-16 profile costs +3,154,012 B
  of compressed geometry.)
* Dynamic buffers: work items 253,536 B; work-item index 2,359,296 B (4 B/px); routing 31,740 B;
  depth / payload / rgba8 / output texture each 2,359,296 B.

### 2.4 Steady-state allocation + CPU submit (CPU only, NOT GPU frame time)

16 `render()` frames after 3 warm-up frames; live wgpu-HAL counters (`wgpu` `counters` feature):

| counter | before | after | Δ |
|---|---:|---:|---:|
| buffers | 16 | 16 | 0 |
| textures / texture_views | 1 / 1 | 1 / 1 | 0 / 0 |
| bind_groups | 6 | 6 | 0 |
| bind_group_layouts | 18 | 18 | 0 |
| render_pipelines / compute_pipelines | 4 / 9 | 4 / 9 | 0 / 0 |
| pipeline_layouts / shader_modules | 11 / 11 | 11 / 11 | 0 / 0 |
| command_encoders | 7 | 19 | +12 (transient per-frame handles, reported separately) |
| memory_allocations / buffer_memory / texture_memory | 0 | 0 | 0 (not reported by this Metal counter set) |

Sum of steady-state GPU resource counters = **0 new allocations** (the proof errors out otherwise).

CPU wall clock around `render()` (uniform writes + encode + submit; `device.poll` is outside the
timer): **min 0.2475 ms, median 0.6083 ms, p95 1.2960 ms, max 3.6277 ms** (16 samples; warm-up
median 1.2009 ms). These are **not** GPU frame-time measurements.

### 2.5 Legacy uncompressed control, hole fix, and its cost

Legacy `UnifiedSceneRenderer` full-LOD0 mesh, same camera/config (`used_hardware_gpu = true`):

| | VisBuf LOD0 cut (grid-snap) | legacy full LOD0 |
|---|---:|---:|
| covered pixels | **399,234 (67.687 %)** | 399,228 (67.686 %) |
| interior holes | **0** | 0 |

* both 399,227; only-visbuf 7; only-legacy 1; **mask IoU 0.999980**;
* depth over 399,227 both-covered pixels: mean abs 6.2e-6 NDC, p95 1.54e-5, max 1.026e-3,
  exact (0.0) matches 1,070.

**G3h follow-up (same proof, same 7,923-item cut).** Re-encoding with the G3h shared-grid options
(`HighPrecision16B`, `GlobalGridSnap::power_of_two(-12)`) takes the previous G3i numbers to:

| metric | local tight-AABB quant (G3i v1) | G3h shared grid (this receipt) |
|---|---:|---:|
| covered pixels | 398,823 (67.617 %) | **399,234 (67.687 %)** |
| interior holes | 373 | **0** |
| both / only-visbuf / only-legacy | 398,820 / 3 / 408 | 399,227 / 7 / 1 |
| mask IoU | 0.998971 | **0.999980** |
| depth mean / p95 / max abs NDC | 6.1e-6 / 1.87e-5 / 6.176e-4 | 6.2e-6 / **1.54e-5** / 1.026e-3 |
| depth exact matches | 1,523 | 1,070 |
| compressed geometry bytes / ratio | 12,989,220 B / 3.8437× | **16,143,232 B / 3.0927×** |
| vertex words | 2,365,509 | 3,154,012 |

The 373 holes are gone at the full 7,923-cluster / 1,006,560-triangle scale as well. G3h's
root cause — per-cluster tight-AABB quantization placing a shared boundary vertex at two
different positions — is addressed by quantizing every LOD0 cluster on one absolute world grid;
the chosen step (`2^-12 m`) is valid for the largest LOD0 cluster span here (8.875626 m = 36,355
cells ≤ 65,535, asserted). The cost is the 16 B/vertex `HighPrecision16B` profile: compressed
geometry grows 12,989,220 → 16,143,232 B (3.84× → 3.09× vs the 49,926,864 B uncompressed
equivalent), and depth **max** gets slightly worse (6.176e-4 → 1.026e-3 NDC) because the shared
world step is coarser than a tight per-cluster AABB step — reported honestly. The new
`visbuf_lod0_frame.png` / `coverage_diff.png` are byte-identical to G3h's fixed 1,460-cluster
images; the legacy control is unchanged. The old G3e backface-cone hypothesis is superseded by
the G3h root cause (the 7,923-cluster all-LOD0 cut had already kept the same 373 holes).

## 3. Gate status / honest limits

**G3i closure condition** ("actual >1M source drawn receipt, no fake arithmetic"): met at
**proof level** — the routing counters report **1,006,560 SW triangles in 7,923 SW clusters**
from a work list the bridge built from the 7,923 LOD0 leaf clusters whose indices sum to
3,019,680; dispatch raster is `[7923, 1, 1]`; all covered pixels are owned by work items ≥ 2,048.

Not done / not claimed:

* **No main view / live editor draw** and no editor presentation receipt: the editor guard is
  updated and unit-tested, but the proof is the example, not the editor frame loop.
* **No GPU hierarchical traversal / GPU-driven cut**: the LOD0 leaf selection is on CPU and
  encoded once before the render loop. No mixed-LOD cut either — all 7,923 items are LOD0.
* **No GPU frame time**; CPU submit numbers only (no timer queries, no frame-time parity).
* **`hw_clusters_count = 0`** — no mode-2 HW rasterization, HW queue/indirect args unconsumed.
* **Interior holes are 0 for this cut** with the G3h shared-grid encoding (were 373). Not a new
  hole fix in this slice: it is the G3h `HighPrecision16B` + `GlobalGridSnap 2^-12 m` option
  applied to the 7,923-cluster full-LOD0 cut. Cost: compressed geometry 12,989,220 →
  16,143,232 B (ratio 3.84× → 3.09×) and depth max 6.176e-4 → 1.026e-3 NDC; depth p95 improves
  1.87e-5 → 1.54e-5.
* Single backend (Apple M5 / Metal), procedural mesh (not an authored asset), no streaming,
  no skinning, no authored material binding; legacy control is coverage/depth only, not payload
  equality.
* The 12-bit payload field still aliases for indices ≥ 2,048 (authoritative index is the extra
  4 B/px `work_item_indices` buffer). Steady-state "allocs" are HAL live-object counters; the
  Metal counter set reports 0 for memory byte/allocation counters.

## 4. Tests run

New/changed tests in `crates/foreplay-editor/src/tessera_view.rs` were run with
`CARGO_TARGET_DIR=/tmp/foreplay-tessera-million-target`:

```sh
cargo test -p foreplay-editor --lib tessera_view::tests -- --test-threads=1
```

Result: **5 passed, 0 failed** (250 filtered out, 8.42 s):

* `draws_items_are_chunked_into_bounded_clusters_bound_to_instances` — ok
* `empty_scenes_fail_closed_instead_of_dropping_geometry` — ok
* `work_item_guard_accepts_more_than_the_legacy_2048_payload_width` — ok (2,056-item scene
  accepted; explicit 2,048 limit still rejected)
* `view_state_is_persistent_and_dispatches_the_compressed_visbuf_path` — ok
* **`view_state_dispatches_more_than_2048_work_items` — ok** (hardware adapter; persistent editor
  view state over 2,056 work items, raster dispatch `[2056, 1, 1]`, rendered frame)

Proof run:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-million-target \
  cargo run --release -p foreplay-render --example tessera_million_draw_slice -- \
  --out docs/design/tessera-million-draw-slice-v1
```

Also compiled the example via `cargo check --release -p foreplay-render --example
tessera_million_draw_slice` (ok).

## 5. Files

| File | Change |
|---|---|
| `crates/foreplay-render/examples/tessera_million_draw_slice.rs` | **new** G3i proof: validated DAG → all 7,923 LOD0 leaf clusters → bridge → one persistent VisBuf renderer ([7923,1,1]) → 1024×576 frame, validation, hashes, HAL steady-state, legacy control |
| `crates/foreplay-render/src/nanite_compressed_visbuf.rs` | `max_work_items_for_device` made `pub` (+ doc); no behaviour change |
| `crates/foreplay-render/src/tessera.rs` | doc comment only (adapter capacity instead of legacy alias) |
| `crates/foreplay-editor/src/tessera_view.rs` | `from_draw_items_with_work_item_limit`; `from_draw_items` no longer capped at 2,048; 3 tests updated/added |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | rebuild call site passes `max_work_items_for_device(device)` |
| `docs/design/tessera-million-draw-slice-v1/README.md` | this document |
| `docs/design/tessera-million-draw-slice-v1/receipt.json` | measured receipt |
| `docs/design/tessera-million-draw-slice-v1/receipt.sha256` | hashes of receipt + PNGs |
| `docs/design/tessera-million-draw-slice-v1/visbuf_lod0_frame.png` | VisBuf verification readback (1024×576) |
| `docs/design/tessera-million-draw-slice-v1/legacy_control.png` | legacy uncompressed control |
| `docs/design/tessera-million-draw-slice-v1/coverage_diff.png` | grey both, red visbuf-only, blue legacy-only, black neither |

`docs/design/continuum-tessera-closure-board.md` was not touched.
