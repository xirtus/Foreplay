# Tessera G3t — conservative Hi-Z occlusion in the GPU hierarchy culler (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave K **G3t** Hi-Z occlusion
**Status:** **Conservative Hi-Z rejection delivered inside the GPU top-down hierarchy traversal**
with a CPU Hi-Z mirror oracle, an independent triangle-level no-false-cull check, and measured
rejection/work reduction. All 13 synthetic cases pass; the existing no-Hi-Z hierarchy results are
unchanged (50-view sweep hash still `0x0d3d3ad661c1ec44`).

Authoritative numbers: [`receipt.json`](receipt.json). Source: `nanite_cluster_gpu.rs`, new
example `tessera_gpu_hierarchy_hiz.rs`; this doc + receipt are new.

This touches only the standalone hierarchy culler. No VisBuf, editor or main-view code was
changed. It uses a known same-camera occluder raster, not previous-frame temporal history.

## 1. What landed

### 1.1 Hierarchy kernel Hi-Z path (`NANITE_CLUSTER_HIERARCHY_CULL_WGSL`)

* A second bind group (`group(1)`) supplies the existing 96-byte `GpuHiZCullUniforms` and an
  `R32Float` max-depth pyramid (`NaniteHiZPyramid`). It is always bound; the default group points
  at a 1×1 dummy texture with Hi-Z disabled, so the plain path has no extra shader variant.
* After the frustum-sphere test, a frustum survivor's **world AABB** (from its world sphere) is
  projected with the pyramid's view-projection. All 8 corners are in front of the near plane and
  the projected box must overlap the screen with NDC depth in `(0,1)`, otherwise the test is
  **skipped** (never culled).
* The clamped screen box picks a mip where it spans ~2 texels; **every** mip texel intersecting
  the box is loaded (loop guard shrinks coverage) and the max is compared with the box's nearest
  NDC depth. Rejection requires `z_min > hiz_max + depth_bias` (strict, `DEFAULT_HIZ_DEPTH_BIAS`
  = 0.0005). Because mip texels are maxima over their covered base texels and the parent sphere
  encloses its children (validated by `validate_cluster_dag`), a rejected node's whole subtree is
  provably behind the depth sample. The rejection returns immediately and prunes the subtree.
* New per-level `hiz_culled` counter (reuses the former 32-byte stats `reserved` word) and three
  global Hi-Z counters (`hiz_tested`, `hiz_culled`, `hiz_skipped`) appended to the state buffer.
  State grows 12 B; a 96 B Hi-Z uniform buffer is added (`15` buffers / `3,003,968 B`, +108 B).

### 1.2 API

* `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz(device, queue, encoder, params, hiz,
  hiz_view_proj, depth_bias)` — forces the Hi-Z flag on in frame uniforms, binds `hiz`, and
  encodes the same 4 indirect cull dispatches + 3 prepare dispatches. `params.view_proj` is the
  natural same-frame value; a previous-frame view-projection can be supplied for temporal tests.
* Plain `encode_cull` still rejects `CULL_FLAG_HIZ_OCCLUSION` (`InvalidInput`, because no pyramid
  is bound). Other unsupported bits are still rejected. Hi-Z is not silently enabled there.
* `GpuHierarchyCullLevelStats::hiz_culled`, `GpuHierarchyCullReadback::{hiz_tested, hiz_culled,
  hiz_skipped}` + `hiz_culled_by_lod_total()`, `HierarchyCullBufferUsage::hiz_uniform_bytes`.
* `HierarchyCullBufferUsage` total, `buffer_count()` (11 + LOD levels) and the 32-byte level stats
  layout docs updated.

### 1.3 CPU oracles and tests

* New `CpuHiZPyramid` (mips read back from the live GPU pyramid; `NaniteHiZPyramid::
  readback_cpu_pyramid`) and `hierarchical_cull_clusters_top_down_hiz(...)` reproduce the GPU
  traversal + exact conservative predicate. It matches the GPU selection, visited count and
  per-level Hi-Z counts on every test/proof case.
* New test `hierarchy_gpu_hiz_occluder_is_a_conservative_subset_and_reduces_work` (20k-rock DAG,
  1024×576 depth raster, left-60% occluder): baseline 108 clusters / 13,761 tris / 317 visited →
  Hi-Z 66 / 8,385 / 280; tested 280, culled 57. It also asserts subset, CPU-Hi-Z equality,
  deterministic repeat, no ancestor overlap, an all-sky control (0 culls, selection identical),
  and a full-screen occluder (root count resolved, 0 selections, only top level visited).
  (The 408-cluster test mesh is below one-workgroup-per-level granularity, so its dispatched
  workgroup count is unchanged; the 1M-DAG proof shows the workgroup reduction.)

## 2. Measured proof (Apple M5 / Metal / IntegratedGpu, 2026-12-22)

Mesh: 1,006,560 tris / 505,421 verts / 20,971 clusters; LOD clusters
`[7923, 4647, 4276, 4125]`, roots only LOD3 (4,125). Depth viewport 1024×576 → Hi-Z 1024×512,
11 mips. 13 cases (control, full screen, left/right/top/bottom 60%, centre window, frame with
centre hole, quarter, band, 3 camera/error variants). 50-view equality of the indirect example was
re-run separately in the same target dir: 50/50 CPU, 50/50 flat, 50/50 records/args/stats/repeat,
sweep hash `0x0d3d3ad661c1ec44` (unchanged).

### 2.1 Aggregate (13 cases)

| metric | no Hi-Z | Hi-Z | reduction |
|---|---:|---:|---:|
| selected clusters | 36,226 | 16,818 | **53.57 %** |
| selected triangles | 4,632,999 | 2,150,522 | **53.58 %** |
| visited hierarchy nodes | 188,341 | 119,833 | **36.37 %** |
| dispatched workgroups | 2,965 | 1,899 | **35.95 %** |

Hi-Z counters over the cases: tested **119,833**, culled **32,295**, skipped **0**.
Sweep wall 474.2 ms (CPU wall incl. staging/readbacks, **not** GPU time).

### 2.2 Correctness checks (all cases)

| check | result |
|---|---:|
| Hi-Z selection ⊆ same-view no-Hi-Z selection | **13 / 13** |
| GPU Hi-Z == CPU Hi-Z mirror (keys, visited, level stats) | **13 / 13** |
| no-Hi-Z GPU == CPU oracle | **13 / 13** |
| no-Hi-Z GPU == flat GPU `cs_cull_clusters` | **13 / 13** |
| deterministic repeat (keys + stats) | **13 / 13** |
| zero ancestor/descendant overlap | **13 / 13** |
| independent triangle-level no-false-cull (single-rect cases) | **11 / 11**; 19,386 omitted cut clusters checked, **0 false culls** |
| no-occluder control (0 culls, identical selection) | pass |
| full-screen wall (selection empty, only roots visited) | pass |

The independent check projects every triangle vertex of each omitted no-Hi-Z cut cluster and
requires it inside the analytic rectangle and behind `z_occ`; this is independent of the mip
sampling in the GPU predicate. `conservative_occluded_but_kept = 1995` counts clusters an exact
per-triangle test would drop but the conservative sphere/AABB + coarse-mip test keeps (the
expected conservative slack).

Representative cases:

| case | base selected → Hi-Z | base visited → Hi-Z | base workgroups → Hi-Z | Hi-Z culled |
|---|---:|---:|---:|---:|
| control-no-occluder | 2828 → 2828 | 15137 → 15137 | 238 → 238 | 0 |
| full-screen-wall | 2828 → 0 | 15137 → 4125 | 238 → 68 | 4125 |
| left-60pct | 2828 → 717 | 15137 → 7013 | 238 → 112 | 3434 |
| center-window | 2828 → 642 | 15137 → 7235 | 238 → 115 | 4034 |
| frame-center-hole | 2828 → 2806 | 15137 → 15133 | 238 → 238 | 238 |
| left60-dist16-fov60 | 2478 → 619 | 14882 → 6613 | 234 → 105 | 3543 |
| left60-err4px | 2218 → 626 | 7128 → 5144 | 114 → 82 | 3255 |

## 3. Commands run (isolated target dir)

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo check -p foreplay-render --lib
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo check -p foreplay-render --example tessera_gpu_hierarchy_hiz
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo test -p foreplay-render --lib \
  nanite_cluster_gpu::tests::hierarchy_gpu_ -- --test-threads=1
#   4 passed (new Hi-Z test + topology + 20-view sweep + multi-instance/flags)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo test -p foreplay-render --lib \
  nanite_cluster_gpu::tests::hierarchical_top_down_cut_matches_flat_gpu_cull
#   1 passed
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo test -p foreplay-render --lib tessera::tests
#   10 passed
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo run --release -p foreplay-render \
  --example tessera_gpu_hierarchy_hiz -- --out docs/design/tessera-gpu-hierarchy-hiz-v1
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-target cargo run --release -p foreplay-render \
  --example tessera_gpu_hierarchy_indirect -- --out /tmp/foreplay-hiz-50view-check
#  50/50 cpu, 50/50 flat, sweep_hash=0x0d3d3ad661c1ec44
```

`cargo check` leaves only the pre-existing `rays_house/denoiser.rs` unused-import warning.

## 4. Limits / next steps (explicit)

1. **Depth input is a known same-camera occluder raster** (constant-depth screen rectangles
   rendered into `Depth32Float`, then `NaniteHiZPyramid` max mips). The API accepts any
   `NaniteHiZPyramid` + `hiz_view_proj` (including a previous-frame projection) but this proof does
   not replay temporal history; temporal disocclusion validity is not claimed.
2. **Standalone proof-gated culler only.** Not wired into VisBuf, the editor GPU-driven view or
   the main frame; no zero-readback steady-state loop. The three prepare passes and uniform writes
   are unchanged (same 7 compute dispatches/cull).
3. **Synthetic scene / one hardware adapter (M5 Metal).** No GPU frame timing; wall numbers
   include readback. Single mesh, one instance in the proof; the depth is a plane, not arbitrary
   rendered geometry.
4. Conservative sphere → world AABB → mip test keeps some truly occluded fine clusters
   (`conservative_occluded_but_kept = 1995`); the skipped counter is for near/off-screen/depth-range
   uncertainty (0 in these views).
5. Existing no-Hi-Z behavior, record layout, draw args and the pinned 50-view sweep hash remain
   unchanged.

## 5. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_gpu.rs` | hierarchy WGSL Hi-Z (`hiz_classify`) + group(1) layout, `encode_cull_with_hiz`, default dummy Hi-Z binding, Hi-Z per-level/global stats + readback, buffer usage/count, `CpuHiZPyramid`, `hierarchical_cull_clusters_top_down_hiz`, `NaniteHiZPyramid::readback_cpu_pyramid`, new GPU test |
| `crates/foreplay-render/examples/tessera_gpu_hierarchy_hiz.rs` | **new** 1M-DAG proof: 13 synthetic occluder cases, CPU/flat baseline + CPU Hi-Z mirror, triangle-level no-false-cull check, metrics receipt |
| `docs/design/tessera-gpu-hierarchy-hiz-v1/README.md` | this document |
| `docs/design/tessera-gpu-hierarchy-hiz-v1/receipt.json` | measured receipt (`all_checks_pass: true`) |

Not touched: `nanite_compressed_visbuf.rs`, `nanite_cluster_pages.rs`, editor/tessera view, Continuum.
