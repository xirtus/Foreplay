# Tessera G3h — the 373 interior holes: no-backface control and global-grid-snap fix (v1)

Date: 2026-12-21. Adapter: Apple M5 / Metal / IntegratedGpu (hardware).
`receipt.json` in this directory is authoritative; this README only summarises it.

## TL;DR

* **The backface normal-cone cull is not the cause of the 373 holes.** The no-backface control
  selects **5,466 clusters / 699,392 triangles** and is actually dispatched through the G3f
  unlimited work-item path (`raster = [5466, 1, 1]`, 282,672 covered pixels come from work
  items ≥ 2048). Coverage, holes, IoU and depth are **bit-identical to the backface-on cut**:
  398,823 covered px, **373 holes**, IoU 0.998971, depth p95 1.87e-5 NDC.
* **The holes are cluster-seam quantization cracks.** The Tessera DAG→VisBuf bridge encoded
  every selected cluster with its own tight AABB `11-11-10` quantization
  (`global_grid_snap: None`), so a boundary vertex shared by two independently encoded clusters
  could round to two slightly different positions. Of the 373 holes, **354 have 4-neighbours
  belonging to different work items** (a seam between two clusters) and 19 sit inside one work
  item; 0 are outside legacy coverage.
* **Fix: encode the DAG selection on one shared global grid.** New
  `TesseraDagVisBufSelection::from_dag_selection_with_options(mesh, selection, ClusterEncodeOptions)`
  lets the caller pass `HighPrecision16B` + `GlobalGridSnap`. With the smallest valid
  power-of-two step (`2^-12 m = 0.000244 m`, 16-16-16 positions) the same 1,460-cluster cut
  renders **399,234 covered px, 0 interior holes**, mask IoU **0.999980**, depth p95 **1.54e-5**
  (mean 6.2e-6, max 1.03e-3 NDC). The legacy full-LOD0 control still passes (399,228 px, 0 holes).
* Selection semantics did not change: hierarchical cut == flat GPU cull on all **50/50** sweep
  views and on the primary view for both flag sets (1,460 and 5,466 clusters), 0
  ancestor-overlap violations.

## Measured matrix (1024×576, primary camera = `tessera_dag_hierarchy` view 0)

| variant | cull flags | work items / clusters | selected tris | covered px | interior holes | seam / same-wi holes | mask IoU | depth mean / p95 / max abs NDC |
|---|---|---|---|---|---|---|---|---|
| backface-on, **local per-cluster quant** (before) | frustum+backface+LOD | 1,460 | 186,706 | 398,823 | **373** | 354 / 19 | 0.998971 | 6.1e-6 / 1.87e-5 / 6.176e-4 |
| **no-backface control**, local quant | frustum+LOD | **5,466** | **699,392** | 398,823 | **373** | 354 / 19 | 0.998971 | 6.1e-6 / 1.87e-5 / 6.176e-4 |
| **fixed**: backface-on, **global grid snap 16-16-16** | frustum+backface+LOD | 1,460 | 186,706 | 399,234 | **0** | 0 / 0 | **0.999980** | 6.2e-6 / **1.54e-5** / 1.026e-3 |
| legacy uncompressed full-LOD0 control | — | 1 mesh / 1,006,560 tris | — | 399,228 | 0 | — | — | reference |

Other numbers from the receipt:

* no-backface control: bridge index count 2,098,176; dispatch `raster [5466,1,1]`,
  `shade [128,72,1]`; `sw_clusters_count=5466`, `sw_triangles_count=699,392`,
  `covered_pixels_from_item_ge_2048=282,672`, `invalid_work_item_pixels=0`; routing clusters ==
  work items and triangles == index_count/3; second frame bit-identical.
* baseline (local quant): dispatch `raster [1460,1,1]`, `covered_pixels_by_lod = [282672, 22947,
  9447, 83757]`, `selected_by_lod = [1050, 76, 29, 305]`, `bridge index_count 560,118`.
* all three cuts: `hw_clusters_count=0` (compressed SW rasterizer), `hw_queue_overflow_count=0`,
  `invalid_work_item_pixels=0`, `snapshot_bit_identical_second_frame=true`.
* fixed grid-snap cut: `covered_pixels_by_lod = [282934, 22973, 9447, 83880]`,
  `only_visbuf=7`, `only_legacy=1`, `both_covered=399,227`, contour change 8 px total.
* legacy control: `used_hardware_gpu=true`, 399,228 px / 67.686 %.

## Root-cause evidence in detail

1. **No-backface control (G3f unlimited path).** `CULL_FLAG_FRUSTUM | CULL_FLAG_LOD`, same
   camera/params. Flat GPU cull and hierarchical traversal both select 5,466 clusters
   (flat `culled_backface=0`, `culled_lod=8,982`); the extra 4,006 active nodes add 512,686
   triangles. The renderer builds, dispatches and rasterizes all 5,466 work items. Coverage,
   holes (373), IoU, depth distribution and even `covered_pixels_by_lod` are unchanged — the
   backface-cone pre-cull only removes clusters whose triangles the SW rasterizer already
   rejects per triangle (`edge_fn_f32 <= 0` in `setup_compressed_triangle`). The Wave F leading
   hypothesis is therefore **rejected**.
2. **Hole-neighbour classification.** For every interior hole pixel the four covered
   4-neighbours are looked up in the depth-resolved `u32 work_item_indices` buffer (the
   authoritative index that also works past the legacy 12-bit payload field):
   * 354 holes: neighbours are not all from one work item → a cluster-boundary seam.
   * 19 holes: all four neighbours share one work item → an intra-cluster (sub-pixel) gap.
   * 0 holes: an uncovered neighbour.
3. **Why seams exist.** `TesseraDagVisBufSelection::from_dag_selection` called
   `push_cluster(..., ClusterEncodeOptions { profile: Full12B, global_grid_snap: None })` for
   every cluster. Each cluster's AABB is tight and independent, so the shared boundary vertex
   quantizes to different local codes in the two clusters (≈ cluster span / 2048).
4. **Fix and its conservative bit budget.** The example now calls the new
   `from_dag_selection_with_options` with
   `profile: HighPrecision16B`, `global_grid_snap: Some(GlobalGridSnap::power_of_two(-12))`.
   In that mode every vertex is rounded to one absolute world grid (`round(p / step)`), so a
   shared vertex becomes the identical integer cell in all clusters and decodes bit-identically.
   The step is chosen from the largest selected-cluster axis span: **8.87563 m** (a coarse QEM
   parent has unusually wide geometry; see blockers) → `8.87563 / 65535 = 1.354e-4 m` →
   smallest valid power of two `2^-12 = 0.00024414 m`. `Full12B` (11-11-10) cannot express that
   span at this resolution, so the 16-16-16 profile is required; it raises compressed geometry
   from 2,394,936 B (12 B/vertex) to 2,975,388 B (16 B/vertex), still 3.09× smaller than the
   9,205,896 B uncompressed equivalent.
5. **Holes after fix: 0** with the same selection (1,460 clusters / 186,706 tris). Mask IoU
   improves 0.998971 → 0.999980; depth p95 improves 1.87e-5 → 1.54e-5. Depth **max** gets a
   little worse (6.18e-4 → 1.03e-3 NDC) because the shared step is coarser than the average
   local AABB step — reported honestly.

## What changed

| file | change |
|---|---|
| `crates/foreplay-render/src/tessera.rs` | new `TesseraDagVisBufSelection::from_dag_selection_with_options(mesh, selection, ClusterEncodeOptions)`; `from_dag_selection` now delegates to it with the old defaults (`Full12B`, local quant), so existing callers are byte-for-byte unchanged. New regression test `dag_selection_bridge_global_grid_snap_shared_boundary_is_bit_identical`: encodes all LOD0 clusters of a 16×16 strip mesh on one grid and asserts a shared boundary vertex decodes to the same `f32` bits in every cluster that references it. |
| `crates/foreplay-render/examples/tessera_holes_fix.rs` | new proof example: builds the same 1,006,560-tri DAG, checks hierarchical vs flat GPU cull (both flag sets + 50-view sweep), renders the local-quant baseline, the 5,466-work-item no-backface control and the global-grid-snap fixed cut, classifies holes by neighbour work-item, compares against the legacy uncompressed control, writes `receipt.json` + PNGs. |
| `docs/design/tessera-holes-fix-v1/*` | this README, receipt, `visbuf_*.png`, `coverage_diff_*.png`, `legacy_control.png`. |
| `docs/design/continuum-tessera-closure-board.md` | G3h row updated. |

Not changed: `nanite_cluster_gpu.rs` (the cone predicate was already conservative; the control
proved it), the cluster builder, the compressed VisBuf renderer, the legacy control path.

## Commands

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine

# proof (writes docs/design/tessera-holes-fix-v1/receipt.json + PNGs)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-holes-target \
  cargo run --release -p foreplay-render --example tessera_holes_fix -- \
    --out docs/design/tessera-holes-fix-v1 \
    --stacks 700 --slices 720 --width 1024 --height 576 --warmup-frames 3

# tests run for this slice (3 passed, 0 failed; 693 filtered out, 2.25 s)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-holes-target \
  cargo test --release -p foreplay-render --lib -- \
    dag_selection_bridge hierarchical_top_down_cut_matches_flat_gpu_cull
```

Test results:

```
test tessera::tests::dag_selection_bridge_global_grid_snap_shared_boundary_is_bit_identical ... ok
test tessera::tests::dag_selection_bridge_encodes_a_mixed_lod_cut_into_visbuf_work_items ... ok
test nanite_cluster_gpu::tests::hierarchical_top_down_cut_matches_flat_gpu_cull ... ok
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 693 filtered out
```

## Oracle review (hierarchical selection vs flat)

* primary view, `frustum|backface|LOD` (flags 7): flat 1,460 visible / hierarchical 1,460,
  selected set equal, 186,706 tris, selected_by_lod `[1050, 76, 29, 305]`, visited 12,983 / 20,971.
* primary view, `frustum|LOD` (flags 5, no backface): flat 5,466 / hierarchical 5,466, set equal,
  699,392 tris, selected_by_lod `[4259, 251, 100, 856]`, visited 12,983, 0 backface-culled.
* 50-view sweep on the **fixed** mesh (default flags, same cameras as G3e): 50/50 views
  hierarchical set == flat GPU cull set.
* ancestor-overlap violations 0 on both primary cuts.
* the builder/cone code was not modified; the selection sets are exactly the Wave F sets.

## Remaining blockers / honest limits

* Single backend/adapter (Apple M5 Metal) and one procedural closed mesh/camera — not an authored
  asset; no second backend.
* Hierarchical traversal remains the CPU reference; no GPU hierarchical dispatch, no steady
  state, no zero-readback draw loop, no GPU frame timing. `read_back_frame` is verification only.
* The fix only applies when the caller uses `from_dag_selection_with_options` with a global grid
  snap (the proof example does). `from_dag_selection` still produces local-quantized clusters
  and therefore the same seam holes; the editor caller guard and payload aliases are untouched.
* A coarse QEM parent with an 8.88 m axis span (out of a ~11.6 m object) forces the grid step
  up to 2^-12 m; this is a hierarchy-geometry quality smell (likely stretched QEM triangles) and
  was **not** investigated. Depth max error therefore increases slightly (see table).
* 19 of the 373 old holes were intra-work-item (not seam) and are gone with the finer 16-16-16
  positions; no separate sub-pixel-raster hypothesis was proven beyond the measured 0 holes.
* Compressed geometry is 16 B/vertex in the fixed variant (2,975,388 B vs 2,394,936 B before),
  and the 16-16-16 profile was not measured on any other scene.
* no GPU timing, no streaming, no skinning, no material binding; legacy control is coverage/depth
  only, not a payload comparison.
