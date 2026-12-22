# Tessera G3d first slice — GPU cluster-DAG cut feeding the compressed VisBuf raster (v1)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave E **G3d** `tessera-dag-first-slice`
**Status:** **first measured DAG/high-count step landed.** Not T-01, not the 1M gate, no main
view. The exact blockers are in §3.

This is the first slice that connects a real `ClusterDagBuilder` hierarchy to the compressed
VisBuf path: build the multi-LOD cluster DAG, let the existing GPU culler
(`NaniteClusterCullerGpu`, `cs_cull_clusters`) produce the visible LOD cut by reading back its
GPU-compacted `GpuVisibleClusterDraw` records, map those selected clusters into
`PackedClusterPool` + `GpuCompressedClusterWorkItem`, and actually rasterize that selection with
`HardwareCompressedVisBufRenderer`. The authoritative numbers are in
[`receipt.json`](receipt.json).

## 1. What landed

### `crates/foreplay-render/src/tessera.rs` — DAG selection → compressed VisBuf bridge

New **`TesseraDagVisBufSelection::from_dag_selection(mesh, &[(cluster_index, instance_id)])`**:

* input is a `ClusteredMesh` (whatever `ClusterDagBuilder` built) plus the selected source
  cluster indices (e.g. the `GpuVisibleClusterDraw::cluster_index` values the GPU culler's
  `readback_indirect_draws` returned);
* for each selected cluster it remaps the cluster's global triangle indices to local `u8`
  indices, re-encodes position/normal/UV through `PackedClusterPool::push_cluster`
  (`ClusterVertexProfile::Full12B`, tight local AABB quantisation) and emits one
  `GpuCompressedClusterWorkItem::new(instance_id, pool_header_index)`;
* returns the pool, the work items and validation/count fields:
  `source_cluster_indices`, `lod_levels`, `instance_ids`, `index_count` (exact sum of
  `index_count`), `clusters_per_lod` (fixed length `mesh.lod_count`), plus `work_items.len()`;
* it **validates** the selection (cluster index in range, index range in bounds, positive
  multiple of 3, source vertex in range, codec triangle/vertex limits) and returns
  `ClusterCodecError::InvalidInput` on violation. It does **not** clip: the caller checks
  `MAX_COMPRESSED_WORK_ITEMS = 2048`;
* unit test `dag_selection_bridge_encodes_a_mixed_lod_cut_into_visbuf_work_items` builds a real
  multi-level DAG from a 40×40 strip grid, encodes a mixed-LOD selection, asserts one pool
  header per selected cluster, `triangle_count == index_count/3`, `vertex_count ==
  unique_vertex_count`, work-item/pool-index mapping, the LOD histogram and the typed
  out-of-range error.

### `crates/foreplay-render/examples/tessera_dag_first_slice.rs` — runnable proof

Deterministic procedural displaced UV-sphere (700×720 stacks/slices, 1,006,560 triangles,
505,421 vertices), real `ClusterDagBuilder` DAG, `NaniteClusterCullerGpu` camera sweep
(50 views), `TesseraDagVisBufSelection` bridge, one `HardwareCompressedVisBufRenderer` built
from the in-cap selection, 3 warm render frames, two verification snapshots, and a
`receipt.json` + `visbuf_dag_frame.png`.

### Documentation

This README plus [`receipt.json`](receipt.json) and [`visbuf_dag_frame.png`](visbuf_dag_frame.png)
(a verification readback, **not** a live view).

## 2. Measured result (receipt.json is authoritative)

Run: 2026-12-21, `CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-target`.

* **Adapter:** `Apple M5`, backend `Metal`, `device_type = IntegratedGpu`,
  `is_hardware_accelerated_report = true`. The proof refuses `DeviceType::Cpu`.
* **Mesh:** 1,006,560 triangles / 505,421 vertices; builder 3,807 ms on this run (4–14 s range
  across runs, host load); 4 LOD levels.
* **DAG (measured by the builder):**

  | LOD | clusters | triangles | unparented clusters (`parent_cluster == None`) |
  |---|---|---|---|
  | 0 | 7,923 | 1,006,560 | 2,079 |
  | 1 | 2,568 | 326,979 | 1,328 |
  | 2 | 486 | 54,759 | 42 |
  | 3 | 134 | 12,530 | 134 |

  Total 11,111 clusters. **LOD0 alone (7,923 clusters) exceeds the flat work-item cap
  (2,048)**, so the old flat path cannot represent the full-detail hierarchy at all. (The
  2,048 × 128 = 262,144 triangle figure is arithmetic — it is recorded as
  `flat_cap_max_triangles_formula` and is **not** a measured count.)
* **GPU cull sweep (50 views; 5 in cap, 45 over cap):** every sweep reads back the GPU-compacted
  records; `ancestor_overlap_violations = 0` and all selected cluster indices are unique in every
  view (watertight error cut, no selected ancestor/descendant pair). The sweep varies distance
  (11.6 m → 7,624 m), FOV (15–90°), off-centre target, and `pixel_error_threshold` (1/2/4/8 px).
  Selected triangles range 256 → 522,102 and the LOD histograms move from all-LOD0 to mixed
  (LOD1/LOD2+). Far full-sphere views plateau at **2,419–2,458 visible clusters — still over
  cap** (see §3).
* **Primary view (camera index 0):** 11.608 m, FOV 40°, 1024×576, 1 px threshold.
  `total_tested = 11,111`; **`visible_draws = 1,460`** (LOD0 1,460 / LOD1 0 / LOD2+ 0);
  `culled_frustum = 3,134`, `culled_backface = 5,663`, `culled_lod = 854`;
  **`selected_triangles = 186,706`** (= 560,118 indices) from the read-back draw array.
* **Bridge:** 1,460 work items, 560,118 indices, 1,460 pool headers,
  435,339 vertex words + 140,035 index words, LOD histogram `[1460, 0, 0, 0]`, 23.1 ms.
* **Compressed VisBuf render** (1 renderer build, 3 warm frames):
  * dispatch: clear `[9216,1,1]`, raster `[1460,1,1]`, finalize `[1,1,1]`, shade `[128,72,1]`,
    composite 3 vertices / 1 instance;
  * routing: `sw_clusters_count = 1460`, `hw_clusters_count = 0`,
    `sw_triangles_count = 186,706`, `hw_triangles_count = 0`, `sw_pixels_written = 399,012`,
    `culled_triangles_count = 48,414`, `contested_pixels_count = 189`,
    `hw_cluster_queue_len = 0`;
  * **covered = 398,823 / 589,824 px (67.62 %)**, covered-by-LOD `[398823]`,
    `invalid_payload_pixels = 0` (every covered pixel decodes to `instance 0` and a work item
    index `< 1,460`), **interior hole pixels = 373** (0.09 % of covered; see §3);
  * compressed geometry 2,394,936 B vs 9,205,896 B equivalent uncompressed (3.84×),
    uncompressed vertex buffer bytes 0;
  * second frame's `rgba8` / `depth_bits` / `payloads` are bit-identical to the first;
  * CPU submit times 1.04 / 0.95 / 2.93 ms (CPU submit, **not** GPU frame time).

Commands:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-target \
  cargo run --release -p foreplay-render --example tessera_dag_first_slice -- \
  --out docs/design/tessera-dag-first-slice-v1
```

## 3. Honest blockers and limits

> **Wave F G3f update (2026-12-21):** the 2,048 compressed-work-item cap described in this
> Wave E document has been removed from `HardwareCompressedVisBufRenderer` /
> `HardwareCompressedVisBufPipeline`; a 3,072-item cut now dispatches and renders. See
> [`tessera-work-item-cap-v1`](../tessera-work-item-cap-v1/README.md). The numbers below remain
> the Wave E state (including the flat in-cap sweep) and are kept as the historical record.

1. **Not a hierarchical GPU traversal.** The "DAG cut" is the existing `cs_cull_clusters`
   one-dispatch test over all `(instance, cluster)` pairs: watertight screen-space error cut
   (`self_err_px < threshold && parent_err_px >= threshold`) plus frustum + backface normal-cone.
   The selected `GpuVisibleClusterDraw` list is read back to the CPU and re-encoded as work
   items; the renderer is built once per camera. There is no steady-state GPU-driven draw path,
   no CPU-free frame loop, no main view.
2. **The builder leaves many unparented roots.** `lod_root_counts = [2079, 1328, 42, 134]`.
   Their `parent_error = ROOT_PARENT_ERROR` so they can never be LOD-culled. Consequently every
   full-sphere view farther than 11.6 m has **2,419–3,412 visible clusters (> 2,048)**: the
   sweep's minimum full-sphere fov-40 err-1 view is exactly the primary (1,460). Raising the
   error threshold to 4–8 px or widening the FOV does not get a centred view below cap
   (`min visible = 2,372–2,387` at those far views). **No centred, mixed-LOD, in-cap cut was
   measured.**
3. **The in-cap primary cut is 100 % LOD0.** It gets under the cap via frustum + backface
   culling (3,134 + 5,663) and the LOD test drops 854 clusters, but no coarser cluster ends up
   in the visible cut. Mixed-LOD, in-cap cuts exist only for off-centre limb views
   (`camera_sweep` indices 24/26/27, e.g. 1,195 clusters `[693, 409, 93]` = 144,029 triangles at
   208.9 m). In an exploratory render of that view the visbuf output covered only **21 px** and
   routed **196 clusters** to the still-unconsumed `hw_cluster_queue`, so it was not chosen as
   the rendering primary (the selection rule is "valid in-cap view with the most selected
   triangles", i.e. camera 0).
4. **373 interior hole pixels (0.09 % of covered)** in the primary frame: background-depth
   pixels fully surrounded by covered pixels. Not diagnosed. A plausible mechanism is the error
   cut dropping 854 LOD0 clusters in favour of LOD1 ancestors that were then removed by the
   earlier frustum/backface cull (culling order), i.e. the visible selection is not watertight;
   subpixel software-raster edges are the other candidate. This frame is therefore not a clean
   mask (the earlier beech T-A slice measured mask IoU 0.99929 vs legacy; here there is no
   legacy control comparison, only the hole count).
5. **No `mode = 2` hardware fallback:** `hw_clusters_count = 0` here, so this frame happens to
   be unaffected; the 196-cluster limb view would not be. `hw_cluster_queue` /
   `hw_indirect_args` remain unconsumed.
6. **Not 1M drawn triangles.** 1,006,560 is the source mesh; the DAG cut's actual GPU-selected
   and rasterized count is 186,706 triangles / 1,460 work items. No >262,144-triangle
   in-cap selection was achieved (impossible under 2,048 × 128); no claim of 1M drawn triangles.
7. Single backend (this host's adapter), no streaming, no skinning, no authored-asset material
   binding, no frame-time parity. Warm-up frames and submit timings are CPU wall clock, not GPU
   timing.

## 4. Tests run

All with `CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-target`, after the changes above:

```sh
cargo test -p foreplay-render --lib tessera::tests
    # 9 passed (incl. the new dag_selection_bridge_... test)
cargo test -p foreplay-render --lib nanite_cluster_codec::tests
    # 5 passed
cargo test -p foreplay-render --lib nanite_compressed_visbuf::tests
    # 4 passed (incl. the GPU-resident texture-output test)
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests
    # 9 passed (incl. the 1.23M-triangle cliff-scale cull/render test and
    # the watertight DAG-cut invariant test)
```

(An initial lib-test compile failed transiently on another agent's in-flight edits in
`unified_pipeline.rs`; it compiled and passed after those edits settled. No file outside the
allowed scope was modified for this slice.)

## 5. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/tessera.rs` | `TesseraDagVisBufSelection` + `from_dag_selection`, new unit test |
| `crates/foreplay-render/examples/tessera_dag_first_slice.rs` | new runnable proof (DAG → GPU cut → bridge → visbuf render → receipt) |
| `docs/design/tessera-dag-first-slice-v1/README.md` | this document |
| `docs/design/tessera-dag-first-slice-v1/receipt.json` | measured run receipt (adapter, DAG, 50-view sweep, primary render, routing, payload/hole checks) |
| `docs/design/tessera-dag-first-slice-v1/visbuf_dag_frame.png` | verification readback frame (not a live view) |

SHA-256 (this run): receipt `9a1c975c…59ac0`, frame `bdfaa76a…0abed` (full values in
[`receipt.sha256`](receipt.sha256)).
