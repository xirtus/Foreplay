# Tessera G3l — first GPU compute top-down cluster-DAG hierarchy traversal (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave H **G3l** `tessera-gpu-hierarchy-v1`
**Status:** **GPU top-down hierarchical cut selected by compute** — 4 level-synchronous compute
dispatches per cull, 50/50 sweep views equal to the CPU oracle (and to the flat GPU cull);
deterministic canonical hashes; dispatch/buffer ledger recorded.

Authoritative numbers are in [`receipt.json`](receipt.json). Source: `nanite_cluster_gpu.rs`,
new example `tessera_gpu_hierarchy_cull.rs`; docs + receipt are new.

This supersedes only Wave F's "no GPU hierarchical dispatch" blocker for the selection step. It
does **not** add GPU timing, a zero-readback steady-state frame loop, main-view integration, or
GPU frame time. `nanite_compressed_visbuf.rs` was not touched.

## 1. What landed

### 1.1 GPU DAG topology ABI (`nanite_cluster_gpu.rs`)

* `GpuClusterDagNode` (16 B): `parent`, `first_child`, `child_count`, `flags` (root bit).
  `parent == u32::MAX` marks a root.
* `GpuClusterDagWorkItem` (8 B): `(instance_index, cluster_index)` frontier entry.
* `GpuHierarchyCullUniforms` (112 B) and `GpuHierarchyPassUniforms` (32 B, one per LOD pass,
  includes the shared-frontier word offsets).
* `GpuHierarchyCullLevelStats` (32 B readback mirror of the atomic per-level counters).
* `ClusterDagGpuTopology::from_mesh(&ClusteredMesh)`: validates the DAG via
  `validate_cluster_dag()` and extracts the parent/child topology, the contiguous child-index
  list (children in ascending cluster order), roots, and per-LOD node counts. **No selection
  data is computed here.**

### 1.2 Compute kernel `cs_hierarchy_cull_clusters` (`NANITE_CLUSTER_HIERARCHY_CULL_WGSL`)

One dispatch processes one LOD level from a GPU frontier, highest LOD first. Per work item
(instance, cluster):

1. frustum sphere reject -> `frustum_culled++`, subtree pruned (no child enqueue);
2. active cut node test (`self_error_px < pixel_error_threshold`, or `lod == 0` when
   `CULL_FLAG_LOD` is off / `INSTANCE_FLAG_FORCE_LOD0` is set);
3. active nodes: local-space backface normal-cone test, then atomically append
   `GpuVisibleClusterDraw` + `GpuDrawIndexedIndirectArgs` (slot = `atomicAdd(selected)`);
4. non-active nodes: atomically append children to the next frontier:
   `base = atomicAdd(frontier_len[lod-1], child_count)` and write
   `(same instance, child_indices[first_child + k])`.

State is one atomic `u32` storage array: `[selected, overflow, frontier_len[L], per-level
stats(L*8)]`. All bindings live in **8 storage buffers** (default WebGPU limit):
clusters, instances, DAG nodes, child indices, shared frontier work-item store (all LOD
levels), visible draws, indirect draws, state/stat counters. Frame uniform + per-LOD pass
uniform are two uniform buffers. A single shared frontier buffer uses static per-level word
offsets passed in `GpuHierarchyPassUniforms`.

**Nothing selected on the CPU is uploaded.** The host uploads topology and metadata only:
`GpuClusterBounds` (sphere/cone/error bits), `GpuClusterInstance` transforms,
`GpuClusterDagNode` parent/child adjacency, child indices, the `(instance, root)` seed for the
top frontier, the state template (zero counters + seeded frontier length), and the pass
uniforms. The only top-frontier seed is the DAG root list (`roots`, 4,125 entries for the 1M
DAG), not a cut.

### 1.3 `NaniteClusterHierarchyCullerGpu`

* `new(&Device, &ClusteredMesh, &[GpuClusterInstance])` validates the DAG, extracts the topology,
  allocates every resident buffer, compiles the pipeline and builds one bind group per LOD.
* `encode_cull(&Queue, &mut CommandEncoder, &NaniteCullParams) -> Result<(), _>` writes the frame
  uniform + state template and encodes one compute pass per LOD level (top down).
* `readback(&Device, &Queue) -> GpuHierarchyCullReadback` returns per-level stats, selected
  records, indirect args, selected count, overflow and frontier lengths. Selection record order
  is GPU atomic race order; canonical comparison uses `sorted_selection_keys()`.
* Reporting API: `dispatch_schedule()`, `dispatch_count()`, `total_workgroups_per_cull()`,
  `buffer_usage()`, `buffer_count()`, `frontier_capacities()`, `frontier_offsets()`,
  `seeded_frontier_items()`.
* Unsupported cull flags (specifically `CULL_FLAG_HIZ_OCCLUSION`) return `InvalidInput` rather
  than being silently ignored. Single mesh per culler, same instance preconditions as the CPU
  oracle (`mesh_info[0] == 0`, `mesh_info[1] >= clusters.len()`).

## 2. Measured receipt (Apple M5 / Metal / IntegratedGpu)

Run: `CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-hierarchy-target`, 2026-12-22.

### 2.1 Mesh / DAG

| | |
|---|---|
| procedural displaced sphere | 1,006,560 tris, 505,421 verts |
| builder | `700 x 720`, LOD clusters `[7,923, 4,647, 4,276, 4,125]` = 20,971 nodes |
| LOD triangles | `[1,006,560, 585,608, 537,980, 518,602]` |
| DAG validation | `validate_cluster_dag()` Ok: roots only at LOD3 (`[0,0,0,4125]`), leaves only LOD0, 16,846 parent edges |
| build diagnostics | pass-through parents 9,980 / parent links 16,846 |
| GPU topology | 20,971 `GpuClusterDagNode` (335,536 B) + 16,846 child indices (67,384 B), roots 4,125 |

### 2.2 Dispatch schedule per cull (same for every camera)

| LOD pass (order) | workgroups | static frontier capacity |
|---|---:|---:|
| 3 | 65 | 4,125 |
| 2 | 67 | 4,276 |
| 1 | 73 | 4,647 |
| 0 | 124 | 7,923 |
| **total** | **329** | **20,971** |

4 compute dispatches/cull, workgroup size 64. `frontier_offsets = [0, 7923, 12570, 16846]`;
top frontier seeded with 4,125 `(instance, root)` items; `max_selected_draws = 20,971`.
**The per-level grid is static (sized from the level node count x instances)**: a pruned
frontier still dispatches those workgroups and early-outs on `frontier_len` — it is not an
indirect/compacted dispatch yet. Actual visited nodes are recorded per view below.

### 2.3 Buffers (13 total, 3,003,812 B)

| buffer | bytes |
|---|---:|
| clusters | 1,342,144 |
| instances | 96 |
| DAG nodes | 335,536 |
| child indices | 67,384 |
| shared frontier work items | 167,768 |
| visible draws | 671,072 |
| indirect draws | 419,420 |
| state/stat atomics | 152 |
| frame uniform | 112 |
| pass uniforms (4) | 128 |
| **total** | **3,003,812** |

### 2.4 50-view sweep vs CPU oracle and flat GPU cull

Same 50 camera specs as the G3e hierarchy proof (17 distance/fov-40 views, 12 fov/offset views,
9 fov-70/90 views, 12 error-budget views).

| check | result |
|---|---:|
| views GPU selection == CPU `hierarchical_cull_clusters_top_down` set | **50 / 50** |
| views GPU selection == flat `cs_cull_clusters` set | **50 / 50** |
| views full selected draw records equal (after canonical sort) | **50 / 50** |
| views indirect draw args multiset equal | **50 / 50** |
| views per-level stats equal (visited/frustum/backface/selected/descended/children) | **50 / 50** |
| views second GPU run canonical hash identical | **50 / 50** |
| views with zero ancestor-overlap violations | **50 / 50** |
| sweep hash (FNV-1a-64 over 50 per-view hashes), run 1 / run 2 | `0x0d3d3ad661c1ec44` / `0x0d3d3ad661c1ec44` |
| visited nodes over sweep | min **4,125** (19.67 % of flat), max **15,363** (73.26 %) |
| compute dispatches over sweep (50 views x 2 GPU runs x 4 passes) | 400 (+ 50 flat culls) |
| hierarchy workgroups dispatched over sweep | 32,900 |
| sweep wall (CPU wall incl. readbacks/validation, **not GPU time**) | 464.015 ms |

The G3e primary camera is view 0 (`dist 11.608 m, fov 40, err 1`): **1,460 clusters /
186,706 tris**, visited **12,983 / 20,971**, selected-by-LOD `[1050, 76, 29, 305]` — identical
to the Wave F CPU result. Its GPU hash is `0xbfa7672fd3a95290`.

### 2.5 Primary view in the new sweep (view 18)

`dist 58.041 m, fov 15, err 1 px, near 50.4954, far 72.551` (selected-triangle-max view):
**4,096 clusters / 519,658 tris**, selected-by-LOD `[2840, 200, 75, 981]`, visited
**15,210 / 20,971** (72.5 %), canonical hash `0x1bb9ae0965cb3d0e` (GPU run 1 == run 2 == CPU
oracle == flat GPU cull).

| LOD | visited | frustum culled | backface culled | selected | descended | children enqueued |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5,626 | 0 | 2,786 | 2,840 | 0 | 0 |
| 1 | 2,832 | 0 | 173 | 200 | 2,459 | 5,626 |
| 2 | 2,627 | 0 | 72 | 75 | 2,480 | 2,832 |
| 3 | 4,125 | 0 | 657 | 981 | 2,487 | 2,627 |

Zero overflow; `dead_end == 0` at every level; visited == frontier length at every level.

## 3. Oracle correction discovered by the GPU kernel

The Wave F CPU oracle evaluated `self_err_px < threshold` from `c.self_error` **without the
instance scale factor**, while the flat WGSL shader uses `self_err_local * max_scale`. With
an identity-scaled instance the two agree (which is why the G3e sweep passed); with a
1.5x-scaled instance the CPU oracle selected a coarser root than both GPU kernels.

Fixed in `hierarchical_cull_clusters_top_down`: `project_error_px_cpu(..., c.self_error *
max_scale, ...)`. This matches the flat cull shader's unit-independent error metric. All
existing tests (identity-scaled) still pass; a new multi-instance test with a 1.5x-scaled
instance covers it (3 instances, `DISABLE_BACKFACE` and `FORCE_LOD0` flags, 5 camera configs).

## 4. Tests run

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-hierarchy-target` on 2026-12-22:

```sh
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::hierarchy_gpu_ -- --nocapture --test-threads=1
# 3 passed:
#   hierarchy_gpu_topology_matches_cpu_parent_child_links
#   hierarchy_gpu_traversal_matches_cpu_oracle_across_a_camera_sweep   (20 views, 3 oracles)
#   hierarchy_gpu_traversal_handles_multiple_instances_and_instance_flags (3 instances, 5 views + Hi-Z rejection)

cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::hierarchical_top_down_cut_matches_flat_gpu_cull
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::cluster_dag_has_roots_only_at_the_top_level_and_every_other_node_has_a_parent
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::watertight_dag_cut_invariant_across_all_distances
cargo test -p foreplay-render --lib tessera::tests       # 10 passed
```

All passed (3 new + 3 targeted existing + 10 tessera). `cargo check -p foreplay-render --lib`
passes (one pre-existing unrelated unused-import warning in rays_house/denoiser.rs).

Proof:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpu-hierarchy-target \
  cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_cull -- \
  --out docs/design/tessera-gpu-hierarchy-v1
```

Receipt SHA-256: `795c770ccf2fa6372b094f1eafc258268055f4c3e6e4b02aeaea21d043a02d39`
(68,160 B, validated JSON).

## 5. Limits / next steps (explicit)

1. **Not integrated into the main view** or `HardwareCompressedVisBufRenderer`. The standalone
   culler emits the same `GpuVisibleClusterDraw` / `GpuDrawIndexedIndirectArgs` ABI as the flat
   culler, so wiring it in is a buffer-bind/ownership step, not a format change.
2. **Fixed-level dispatch grid**, not indirect dispatch: each level's workgroup count is
   `ceil(level_nodes * instances / 64)`, even when pruning leaves the frontier much smaller.
   The frontier itself is a GPU queue (atomic append + per-level length); GPU-computed
   workgroup counts / `dispatch_workgroups_indirect` are the next step.
3. **Readback is required to verify the cut.** Each view does state readback + output readback
   and a second full GPU run for the deterministic hash; no zero-readback steady-state loop.
   All millisecond numbers are CPU wall time including staging maps, not GPU timing.
4. **No Hi-Z occlusion in this kernel** (`CULL_FLAG_HIZ_OCCLUSION` is rejected). The flat
   `cs_cull_clusters` Hi-Z path is unchanged.
5. **Single mesh per culler**; multi-mesh traversal, skinning, streaming, and WebGPU browser
   validation are not covered. One hardware adapter (M5/Metal) was measured.
6. The procedural mesh / hierarchy is weak at 1 px (the G3e note still applies: pass-through
   parents dominate the coarse LODs); this proof measures selection set equality, not geometric
   reduction.

## 6. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_gpu.rs` | GPU DAG topology ABI + `ClusterDagGpuTopology`, `NANITE_CLUSTER_HIERARCHY_CULL_WGSL`, `NaniteClusterHierarchyCullerGpu` (encode/readback/dispatch/buffer ledger), CPU oracle scale fix, 3 new tests |
| `crates/foreplay-render/examples/tessera_gpu_hierarchy_cull.rs` | **new** 1M DAG -> GPU hierarchy traversal vs CPU/flat oracles over the 50-view sweep, dispatch/buffer/hash receipt |
| `docs/design/tessera-gpu-hierarchy-v1/README.md` | this document |
| `docs/design/tessera-gpu-hierarchy-v1/receipt.json` | measured receipt (`all_checks_pass: true`) |

Not touched: `nanite_compressed_visbuf.rs` and `tessera.rs` (out of scope).
