# Tessera G3e — complete cluster DAG, top-down hierarchical cut traversal, legacy control (v1)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave F **G3e** `tessera-dag-hierarchy-v1`
**Status:** **hierarchy builder fixed (complete, validated DAG); first top-down hierarchical
traversal landed and measured; legacy uncompressed control added; hole pixels classified.**
Not T-01, not the 1M gate, no main view, no GPU hierarchical dispatch.

Authoritative numbers are in [`receipt.json`](receipt.json). Source: `nanite_cluster_gpu.rs`,
`examples/tessera_dag_hierarchy.rs`; `tessera.rs` bridge is reused unchanged.

## 1. What landed

### 1.1 `ClusterDagBuilder` hierarchy fix (`nanite_cluster_gpu.rs`)

The Wave E builder left **interior roots**: a spatial singleton or a group whose boundary-locked
QEM simplification failed was silently skipped, so its `parent_cluster` stayed `None` and
`parent_error == ROOT_PARENT_ERROR`. Those nodes could never pass the watertight LOD test
(`self_px < T <= parent_px`) and stayed in every cut forever.

Fix: the level loop now covers **every** current-level cluster with exactly one parent at the
next level:

* a group that QEM-simplifies produces a normal simplified parent (unchanged);
* a group that fails retries as pairs (unchanged), and every pair/singleton that still fails gets
  a **pass-through parent**: the same triangles copied to the next LOD level with `lod_level+1`
  and a **strictly larger** `self_error` (`child_err + max(1e-4 * mesh_radius, 1e-4*child_err)`),
  linked with the same child/parent sphere-enclosure + `parent_error == parent.self_error` rule.

Because the pass-through parent draws the identical triangle set, the extra declared error is
conservative (no new surface error). The strict error increase keeps the watertight cut
invariant (`self<T<=parent` picks exactly one node on every leaf→root path).

New public API:

* `ClusterDagBuilder::try_build_with_diagnostics(...) -> (ClusteredMesh, ClusterDagBuildDiagnostics)`
  — `groups_attempted/simplified`, `pair_fallback_groups`, `pair_fallbacks_simplified`,
  `pass_through_parents`, `parent_links`.
* `ClusteredMesh::cluster_dag_stats() -> ClusterDagStats` — nodes/roots/leaves/parent-edges per LOD,
  max children per parent.
* `ClusteredMesh::validate_cluster_dag() -> Result<ClusterDagStats, String>` — parent index in
  range; parent is exactly LOD+1; `child.parent_error == parent.self_error`; parent sphere
  encloses child sphere; error monotone; **roots only at top LOD with ROOT_PARENT_ERROR**;
  leaves only at LOD0; parent chains terminate. Returns the first violation as `Err`.

### 1.2 First top-down hierarchical culling traversal (`nanite_cluster_gpu.rs`)

New **`hierarchical_cull_clusters_top_down(mesh, &instances, &params)`** (CPU reference
implementation) plus `HierarchicalClusterCut` / `HierarchicalCullLevelStats` telemetry:

* starts at the root set (top LOD), not at all clusters;
* a node outside the frustum sphere is rejected and its subtree is **pruned** (spheres enclose);
* a node with `self_error_px < pixel_error_threshold` is the active cut node; it is kept unless
  its own backface normal cone rejects it (a rejected active node ends its subtree, same as flat);
* otherwise descend into its children (the complete hierarchy guarantees no dead ends).

Per level it reports `frontier_nodes`, `visited`, `frustum_culled`, `backface_culled`, `selected`,
`descended`, `children_enqueued`. The function validates the DAG first and only accepts a single
`ClusteredMesh` (`mesh_info[0] == 0`), `base_vertex = 0`, `draw_flags = instance index`.

### 1.3 Proof (`examples/tessera_dag_hierarchy.rs`, new) + legacy control

* 1,006,560-tri displaced sphere → validated DAG → GPU flat cull oracle (`cs_cull_clusters`) and
  top-down hierarchical traversal on **all 50 sweep views**, comparing the exact selected cluster
  sets; records visited/selected per LOD for the primary view.
* Flat full-detail baseline: same GPU cull with `CULL_FLAG_LOD` cleared (all visible LOD0
  clusters) as the "flat" comparison for clusters/triangles.
* Bridges the **hierarchical** selection through `TesseraDagVisBufSelection::from_dag_selection`
  into `HardwareCompressedVisBufRenderer`, renders/snapshots it.
* **Legacy uncompressed control:** `UnifiedSceneRenderer` draws the full LOD0 mesh from the same
  camera (hardware GPU report true) → `legacy_control.png`; masks compared, `coverage_diff.png`
  written (grey both, red visbuf-only, blue legacy-only, black neither).
* Classifies the 373 interior holes by legacy coverage and records sample pixel coordinates.

## 2. Measured result (receipt.json authoritative)

Run: 2026-12-21, `CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-hierarchy-target`,
adapter Apple M5 / Metal / IntegratedGpu (refuses `DeviceType::Cpu`).

### 2.1 Complete DAG (1,006,560 tris / 505,421 verts, builder 16,476 ms)

| LOD | nodes | triangles | roots (`parent_cluster == None`) | leaves |
|---|---|---|---|---|
| 0 | 7,923 | 1,006,560 | **0** | 7,923 |
| 1 | 4,647 | 585,608 | **0** | 0 |
| 2 | 4,276 | 537,980 | **0** | 0 |
| 3 | 4,125 | 518,602 | 4,125 (top level only) | 0 |

* 20,971 clusters, **16,846 parent edges + 4,125 top-level roots = 20,971**, max children 4.
* `roots_by_lod = [0, 0, 0, 4125]` (Wave E: `[2079, 1328, 42, 134]` → **0 interior roots**).
* `leaves_by_lod = [7923, 0, 0, 0]`; `validate_cluster_dag()` **Ok**. Only top-level roots carry
  `ROOT_PARENT_ERROR`; every non-root's `parent_error == parent.self_error`.
* Build diagnostics: groups attempted 11,904 / simplified 365; pair-fallback groups 3,847 /
  pairs simplified 2,703; **pass-through parents 9,980**; parent links 16,846.
* QEM quality is still weak (the 4 levels hold 4,647/4,276/4,125 clusters and
  585k/538k/519k triangles against 7,923/1.0M at LOD0). This is visible in §2.3.

### 2.2 Top-down traversal vs flat GPU oracle (50 sweep views)

* **All 50/50 views: the hierarchical selected cluster index set == flat GPU cull selected set**
  (`views_matching_flat_oracle = 50`). 5 in-cap / 45 over-cap views; ancestor-overlap violations 0.
* Primary camera (index 0: 11.608 m, FOV 40°, 1024×576, 1 px):
  * flat GPU cull: 20,971 tested → 1,460 visible, 186,706 tris, LOD histogram `[1050, 76, 29, 305]`.
  * top-down traversal: **12,983 nodes visited / 20,971 flat-tested (61.9 %)**, **1,460 selected**,
    186,706 tris, LOD histogram `[1050, 76, 29, 305]`.

  | LOD | frontier | visited | frustum-culled | backface-culled | selected | descended | children enqueued |
  |---|---|---|---|---|---|---|---|
  | 0 | 4,490 | 4,490 | 231 | 3,209 | 1,050 | 0 | 0 |
  | 1 | 2,259 | 2,259 | 28 | 175 | 76 | 1,980 | 4,490 |
  | 2 | 2,109 | 2,109 | 19 | 71 | 29 | 1,990 | 2,259 |
  | 3 | 4,125 | 4,125 | 1,278 | 551 | 305 | 1,991 | 2,109 |

  Selected pixels by LOD: `[282672, 22947, 9447, 83757]` (covered 398,823 px = 67.62 %).
  Minimum visited over the sweep: 4,125 / 20,971 (19.7 %, far full-sphere views where only the
  top-level roots are visited).

### 2.3 Reduction vs flat full-detail (LOD disabled)

* **Primary view: no reduction** — hierarchical 1,460 clusters / 186,706 tris == flat-LOD0
  baseline 1,460 / 186,706 (`cluster_ratio = triangle_ratio = 1.0`). Reason: at 1 px the selected
  non-LOD0 nodes are pass-through parents (same triangle set as a leaf) because the QEM parents'
  error is above budget at this distance; the cut is a relabelled leaf cut, not a smaller
  triangle set.
* **Higher error budgets / far views do reduce** (per-view in `flat_baseline_per_view`):
  * view 15 (5083 m, 1 px): hier **2,809 clusters / 350,690 tris** vs flat LOD0 4,850 / 613,292
    (57.9 % / 57.2 %);
  * view 43 (46.4 m, 4 px, mixed `[129,91,35,2192]`): hier **2,447 / 308,478** vs flat
    **3,893 / 494,606** (62.9 % / 62.4 %);
  * view 44 (69.6 m, 4 px): hier 2,614 / 327,149 vs flat 4,337 / 548,885.
* So the traversal work always drops, but real geometric reduction from the mixed-LOD cut only
  appears at coarser error budgets; the QEM hierarchy is too weak for a 1 px reduction.

### 2.4 VisBuf render (hierarchical selection)

* Bridge: 1,460 work items, 560,118 indices, LOD histogram `[1050,76,29,305]`, 1,460 pool
  headers, 435,339 vertex words + 140,035 index words, 72.0 ms; `bridge.index_count` ==
  hierarchical == flat selected index count; per-record LOD/cluster/instance match.
* Dispatch: clear `[9216,1,1]`, raster `[1460,1,1]`, finalize `[1,1,1]`, shade `[128,72,1]`,
  composite 3 vertices / 1 instance.
* Routing: `sw_clusters_count = 1460`, `hw_clusters_count = 0`, `sw_triangles_count = 186,706`,
  `hw_triangles_count = 0`, `sw_pixels_written = 398,999`, `culled_triangles_count = 48,414`,
  `contested_pixels_count = 176`, `hw_queue_overflow_count = 0`, `hw_cluster_queue_len = 0`.
* covered 398,823 / 589,824 px (67.62 %), **invalid payload pixels 0**, second frame
  bit-identical; compressed geometry 2,394,936 B vs 9,205,896 B equivalent (3.84×), uncompressed
  vertex buffer 0; CPU submit 0.62 / 0.49 / 0.38 ms (CPU submit, **not** GPU frame time).

### 2.5 Legacy uncompressed control and hole classification

* Legacy `UnifiedSceneRenderer` full-LOD0 mesh (same camera, hardware GPU true):
  **399,228 covered px** (67.686 %), **interior holes 0**.
* Coverage vs visbuf: both 398,820, **only-visbuf 3**, **only-legacy 408**, **mask IoU 0.998971**;
  depth mean abs 6.1e-6, p95 1.87e-5, max 6.18e-4 NDC.
* **Interior hole pixels = 373** (same count and same covered count as Wave E): **all 373 are
  legacy-covered, 0 outside the legacy silhouette**. So they are confirmed *missing visbuf
  coverage inside the true silhouette*, not a silhouette/edge discrepancy.
* Diagnosis:
  * the builder fix and the mixed-LOD cut did not change the hole count (373 before and after);
    the primary cut's triangle set is the same (pass-through relabelling), so this is consistent.
  * the leading mechanism is the coarse-level **backface normal-cone test**: at the primary view
    4,006 active-cut nodes are rejected by the backface cone (`backface_culled_by_lod` sums to
    4006 — selected + backface-culled = 5,466 active nodes). A no-backface control at this view
    would therefore select 5,466 clusters, **above the 2,048 visbuf work-item cap**, so it cannot
    be rasterized with the current flat-visbuf renderer (cap is G3f's scope) and the
    backface-off hypothesis was not confirmed by a rendered control.
  * subpixel software-raster seams remain the other candidate; not separated in this slice.
  * **Not root-caused / not fixed.** Needs a no-backface render after the work-item cap is lifted
    (G3f) or a conservative parent normal cone in the builder.

## 3. Remaining blockers (exact)

1. **No GPU hierarchical traversal.** The top-down traversal is the CPU reference; the GPU flat
   cull is the oracle. No GPU hierarchy dispatch/queue, no steady-state GPU-driven cut, no
   zero-readback frame loop, no main view.
2. **1M gate still not met.** Source LOD0 1,006,560 tris; primary hierarchy cut selects
   186,706 tris / 1,460 clusters (in cap), not 1M drawn. LOD0 (7,923 clusters) is over the
   2,048 work-item cap.
3. **Hierarchy still weakly simplified.** 9,980 of 16,846 links are pass-through parents;
   `[7923, 4647, 4276, 4125]` clusters / `[1.006M, 0.586M, 0.538M, 0.519M]` triangles. The
   1 px primary cut shows no cluster/triangle reduction vs flat LOD0 (ratio 1.0); reductions exist
   at 4 px / far views (57.9–62.9 % of flat LOD0). The QEM simplifier saturates on locked group
   boundary vertices; grouping larger (group_size 8) or adding levels was measured *worse/no
   better* in exploration and is not in the receipt.
4. **373 holes — superseded by G3h (fixed).** Confirmed inside the legacy silhouette / legacy
   has 0 interior holes; all 373 occurred unchanged after the builder fix. G3h rendered the
   backface-off control on the G3f unlimited path (5,466 items) and got the same 373 holes, so
   the backface cone was *not* the cause: 354 holes sit at cluster seams (different work-item
   neighbours). Global-grid-snap encoding (`from_dag_selection_with_options`, 16-16-16) gives
   0 holes, IoU 0.999980, depth p95 1.54e-5. See
   [tessera-holes-fix-v1](../tessera-holes-fix-v1/README.md).
5. Single backend (this host's adapter), no streaming, no skinning, no authored material binding,
   no frame-time parity; submit times are CPU wall clock.
6. `hw_clusters_count = 0` here, so this frame does not exercise the un-rasterized `mode = 2`
   HW route (`hw_cluster_queue`/indirect args still unconsumed).

## 4. Tests run (CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-hierarchy-target)

```sh
cargo test -p foreplay-render --lib -- \
  nanite_cluster_gpu::tests::hierarchical_top_down_cut_matches_flat_gpu_cull \
  nanite_cluster_gpu::tests::cluster_dag_has_roots_only_at_the_top_level_and_every_other_node_has_a_parent \
  nanite_cluster_gpu::tests::watertight_dag_cut_invariant_across_all_distances \
  nanite_cluster_gpu::tests::morton_clustering_preserves_100_percent_of_20k_rock_triangles \
  tessera::tests
```

Result: **13 passed, 0 failed**. New tests:

* `cluster_dag_has_roots_only_at_the_top_level_and_every_other_node_has_a_parent` — builds the
  20k rock DAG, `validate_cluster_dag()` Ok, no interior roots, leaves only LOD0, edge+root ==
  node count.
* `hierarchical_top_down_cut_matches_flat_gpu_cull` — live Metal: hierarchical traversal's
  selected cluster index set == flat GPU cull set for both the LOD cut and the LOD-disabled
  flat-LOD0 baseline; visited < flat-tested for the LOD cut; per-level telemetry sums.
* existing `watertight_dag_cut_invariant_across_all_distances` passes; existing
  `morton_clustering_preserves_100_percent_of_20k_rock_triangles` passes with its old
  "LOD1 < half of LOD0" assertion changed to "LOD1 < LOD0": the old bound only held because the
  buggy builder dropped unparented clusters (LOD1 11,792 tris vs LOD0 20,394; it is now a
  complete hierarchy).
* `tessera::tests` (incl. `dag_selection_bridge_encodes_a_mixed_lod_cut_into_visbuf_work_items`)
  still pass.

Proof command:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-dag-hierarchy-target \
  cargo run --release -p foreplay-render --example tessera_dag_hierarchy -- \
  --out docs/design/tessera-dag-hierarchy-v1
```

Measured run (2026-12-21): builder 16,476 ms, 50-view sweep all match, primary 1,460 clusters /
186,706 tris, visited 12,983/20,971, coverage 398,823 px, holes 373 (all legacy-covered),
legacy mask IoU 0.998971, depth p95 1.87e-5.

## 5. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_gpu.rs` | complete hierarchy (pass-through parents), `ClusterDagBuildDiagnostics`, `ClusterDagStats`, `cluster_dag_stats()`, `validate_cluster_dag()`, `hierarchical_cull_clusters_top_down`, `HierarchicalClusterCut`/`HierarchicalCullLevelStats`, 2 new tests |
| `crates/foreplay-render/examples/tessera_dag_hierarchy.rs` | **new** G3e proof (validated DAG → top-down traversal vs flat GPU oracle → flat-LOD0 baseline → hier VisBuf render → legacy UnifiedSceneRenderer control → hole classification) |
| `docs/design/tessera-dag-hierarchy-v1/README.md` | this document |
| `docs/design/tessera-dag-hierarchy-v1/receipt.json` | measured receipt |
| `docs/design/tessera-dag-hierarchy-v1/visbuf_hier_frame.png` | VisBuf verification readback (same bytes as G3d frame: same triangle set) |
| `docs/design/tessera-dag-hierarchy-v1/legacy_control.png` | legacy uncompressed `UnifiedSceneRenderer` control |
| `docs/design/tessera-dag-hierarchy-v1/coverage_diff.png` | grey both, red visbuf-only (3), blue legacy-only (408), black neither |

`tessera.rs` is unchanged — the existing `TesseraDagVisBufSelection::from_dag_selection` bridge
is reused by the new proof.

SHA-256 (this run): receipt `3060909e…6d4565`, frame `bdfaa76a…00abed`,
legacy `1dceb608…8adcb1`, diff `819a0607…b82a3c`.
