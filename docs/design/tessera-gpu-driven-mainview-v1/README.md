# Tessera G3s — GPU-driven hierarchical VisBuf in the editor 3D view (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave J **G3s** — first real editor integration of the Wave I GPU-driven hierarchy →
compressed VisBuf path.
**Status:** **new `ViewMode3D::TesseraVisBufGpuDriven` editor view** builds a real multi-LOD cluster
DAG from the editor viewport's actual `HardwareDrawItem3D` mesh, culls it on the GPU with
`NaniteClusterHierarchyCullerGpu`, and renders through
`HardwareCompressedVisBufRenderer::new_gpu_driven` (GPU-produced work items, indirect SW raster
dispatch) in one submission. Headless editor-UI capture at 1440×900 with the active viewport at
512×300 on Apple M5 / Metal: **4 selected → 4 produced work items** (168 triangles, 0 overflow),
**8 compute dispatches/frame**, **0** depth / rgba8 / resolved-identity mismatches vs the
CPU-bridge oracle, **0** steady-state GPU resource allocations (16-frame window, no readbacks),
legacy-control mask IoU **0.999841**. The existing flat `TesseraVisBuf` view and all its tests
still pass.

Authoritative numbers: [`receipt.json`](receipt.json) (SHA-256 in [`receipt.sha256`](receipt.sha256)).
Source: `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` (new),
`crates/foreplay-editor/src/tabs/viewport_3d.rs` (new view mode + view-state path),
`crates/foreplay-editor/examples/tessera_gpu_driven_view_capture.rs` (new capture/receipt).
`t01_closed = false` — this is a first main-view integration, not T-01 closure.

## 1. What landed

### 1.1 New editor view mode `ViewMode3D::TesseraVisBufGpuDriven`

* `ViewMode3D` gains `TesseraVisBufGpuDriven` ("Tessera VisBuf (GPU-driven hierarchy)" in the
  view-mode combo; `--view-mode tessera-gpu-driven` / `gpudriven` / `tesseradag` in `main.rs`).
* `Viewport3dResidentState` gains a persistent `tessera_gpu_driven_view:
  Option<TesseraGpuDrivenViewState>`, its egui texture handle, build counter, error string and
  last camera. `draw_tessera_gpu_driven_viewport` mirrors the existing padded-aspect viewport
  presentation (512×300 target for the 1440×900 capture window, centred UV crop).
* The new mode presents through the editor's existing CPU presentation copy (bridge texture →
  `ColorImage` → egui `TextureHandle`); zero-copy egui present is not wired for this mode.
* The existing `ViewMode3D::TesseraVisBuf` path and its `from_draw_items` flat chunker are
  unchanged.

### 1.2 Real DAG from the actual editor mesh

`TesseraGpuDrivenScene::from_draw_items(&[HardwareDrawItem3D])`:

* Converts the viewport's actual mesh (`vertices` position/normal/uv + `indices`) into a
  `ClusteredMesh` via `ClusterDagBuilder::try_build_with_diagnostics(ClusterBuildConfig::default(),
  ...)`, then `validate_cluster_dag()`.
* Every geometry-bearing draw item must share the same geometry (one DAG per view; the
  hierarchical culler traverses a single `ClusteredMesh`). Different-geometry draw items fail
  closed with an explicit error — **multi-mesh hierarchy traversal is a missing piece**.
  Each draw item becomes one instance (`GpuClusterInstance` + `GpuVisBufInstance`, model matrix
  from the draw item).
* Static **identity-indexed** geometry pool over every DAG cluster at every LOD
  (`TesseraDagVisBufSelection::from_dag_selection_with_options(&mesh, &[(0,0),(1,0),…],
  encode_options)`, `HighPrecision16B` + global grid snap `2^-12 m`): pool header `i` is DAG
  cluster `i`; the CPU work-item list returned by that bridge is dropped and never uploaded
  (`let _ = identity.work_items`; the renderer is built with `new_gpu_driven`, which allocates a
  zeroed capacity work-item buffer).
* The hierarchy culler gets `GpuClusterInstance` placements. `TesseraGpuDrivenViewState::new`
  builds `NaniteClusterHierarchyCullerGpu::new` + `new_gpu_driven(device, width, height,
  &identity_pool, &instances, culler.visbuf_selection_source())` inside a wgpu `Validation`
  error scope (same pattern as the flat view).

### 1.3 One submission per frame, no CPU-selected ids

`TesseraGpuDrivenViewState::submit_draw` records into **one** command encoder and submits once:

1. `NaniteClusterHierarchyCullerGpu::encode_cull` — one compute dispatch per non-empty LOD level
   (top down), static per-level frontier capacity (not yet indirect).
2. `HardwareCompressedVisBufRenderer::encode_gpu_driven_frame` — `cs_hierarchy_selection_to_visbuf_work_items`
   (reads the culler's `visible_draws` + atomic `state`; writes work items and the
   `[selected_count,1,1]` indirect args) → clear → **`dispatch_workgroups_indirect` SW raster**
   → finalize → indirect HW fallback → shade.
3. `composite_into_view` into the `ZeroCopyViewportBridge` texture.

The draw path has no readback and no selection upload. `verification_cull_readback`,
`verification_work_items` and `verification_snapshot` are verification-only and called once
**after** the frame loop and steady window.

## 2. Measured — Apple M5 / Metal, 512×300 viewport (1440×900 editor UI)

Frame loop: 6 real headless editor UI frames through `app.render_ui` → `tabs::viewport_3d::show` →
`draw_tessera_gpu_driven_viewport`; 1 persistent view build; 6 presented frames (1 presentation
readback each). Whole-loop + creation + 24 per-frame wgpu `Validation` scopes clean.

### 2.1 Scene / DAG / identity pool

| item | value |
|---|---:|
| editor draw item | 1 (`MeshInstance3D`, `polyamour_primitive = Sphere`, resolved from the real Polyamour primitive) |
| source mesh | 168 triangles / 504 vertices |
| DAG (`ClusterDagBuilder`) | **5 clusters**, **2 LOD** levels: `[4, 1]` clusters, `[168, 128]` triangles |
| DAG structure | 4 edges, 1 root (LOD1), 4 leaves (LOD0), max 4 children; `validate_cluster_dag` OK; QEM group simplified 1/1, 4 parent links |
| identity pool | 5 headers, 2,280 vertex words, 224 index words; `HighPrecision16B` + `GlobalGridSnap 2^-12 m` |
| compressed geometry | **10,336 B** vs 30,912 B equivalent (**2.9907×**); uncompressed vertex buffer 0 B |
| GPU-driven work-item capacity | 5 (= culler `max_selected_draws` = clusters × 1 instance); zeroed at construction |

### 2.2 Selection / produce (GPU; readback only for verification)

| item | value |
|---|---:|
| hierarchy cull dispatches | **2** (LOD1: 1 wg, LOD0: 1 wg), 2 wg total |
| nodes visited / frontier lengths | 5; `[4, 1]` |
| selected | **4 clusters / 168 triangles**, by LOD `[4, 0]` |
| GPU-produced work items | **4** (`produced_count = selected_count = 4`), 0 overflow |
| raster indirect args | **`[4, 1, 1]`** (capacity grid is `[5, 1, 1]`) |
| produced == readback visible records | 4 / 4 slot-for-slot (instance, cluster, zero constant fields, header triangle count) |
| CPU selected ids uploaded | **0** |

The LOD1 root cluster (128 triangles) was descended into its 4 LOD0 children at the 1 px error
threshold, so the cut is all-LOD0 for this camera; the traversal (5 nodes visited) is the real
hierarchy path.

### 2.3 Dispatch ledger (per frame)

| pass | value |
|---|---:|
| hierarchy cull | 2 dispatches, 2 workgroups (static per-LOD frontier capacity) |
| work-item produce | 1 dispatch, **1** workgroup (static `ceil(5/64)` capacity grid; GPU early-out) |
| clear | `[2400, 1, 1]` |
| SW raster | **1 indirect**, args `[4, 1, 1]` |
| finalize | `[1, 1, 1]` |
| HW queue fallback | 1 indirect, args `[0, 0, 1]` (empty queue) |
| shade | `[64, 38, 1]` |
| composite | 3 vertices / 1 instance |
| **total compute dispatches** | **8** (= 2 cull + produce + clear + raster + finalize + HW fallback + shade) |
| culler buffers | 12 buffers, 1,092 B |

### 2.4 Oracle and legacy-control comparison

The CPU-bridge oracle is built only from the **verification readback** selection
(sorted `(instance, cluster)` keys → `TesseraDagVisBufSelection::from_dag_selection_with_options`
→ `HardwareCompressedVisBufPipeline::execute`). It is never fed into the editor renderer.

| check | result |
|---|---:|
| covered pixels GPU / oracle | **25,100 / 25,100** (16.341 % of 512×300) |
| depth mismatch pixels | **0** |
| rgba8 mismatch pixels | **0** |
| resolved-identity mismatch pixels | **0** |
| identity hash (FNV-1a-64) GPU / oracle | `0x091950b8011483d1` / same |
| depth hash GPU / oracle | `0xd6d02c51870361a7` / same |
| rgba8 hash GPU / oracle | `0x0b5bdccf64de7fe1` / same |
| raw payload / raw work-item index arrays equal | true / true (this small cull happened to preserve sorted order) |
| sw clusters / sw triangles equal | true / true (4 / 168) |
| composite texture == visbuf output frame | true |
| legacy control (flat LOD0 `UnifiedSceneRenderer`) mask IoU | **0.999841** (both 25,099; only GPU 1; only legacy 3) |
| legacy depth p95 abs NDC | 4.232e-6 (mean 2.006e-6) |

The legacy control is the editor viewport's existing uncompressed `UnifiedSceneRenderer` frame at
the same camera and 512×300 target; the hierarchical cut selected only LOD0 here so the two
coverage masks agree to the silhouette tide.

### 2.5 Steady state (3 warm-up + 16 measured `render_frame_gpu_only` frames, no readbacks)

| counter | delta |
|---|---:|
| buffers, textures, texture_views | 0, 0, 0 |
| bind_groups, bind_group_layouts | 0, 0 |
| render/compute pipelines, pipeline_layouts, shader_modules | 0, 0, 0, 0 |
| memory_allocations / buffer_memory / texture_memory | 0, 0, 0 |
| command_encoders | 0 |
| **resource delta sum** | **0** |

Host wall around encode+submit for one GPU-driven frame (cull + produce + clear + indirect raster
+ finalize + indirect HW fallback + shade + composite; **not GPU time**), release-profile receipt
(`build_profile = release`): min **0.5555 ms**, median **1.315 ms**, p95 **2.664 ms**, max
**2.664 ms** over the 16 measured frames. Another loaded/debug-profile run was also recorded in
the same `steady_state` block shape; the checked-in receipt is the authoritative run. The host
timing is not a GPU frame-time claim.

## 3. Tests run

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-gpudriven-target`, 2026-12-22:

```sh
cargo test -p foreplay-editor --lib tessera_gpu_driven -- --test-threads=1
# 4 passed:
#   tessera_gpu_driven_view::tests::gpu_driven_scene_builds_dag_and_identity_pool_from_editor_draw_items
#   tessera_gpu_driven_view::tests::gpu_driven_scene_fails_closed_for_empty_or_mixed_geometry
#   tessera_gpu_driven_view::tests::gpu_driven_view_state_uses_indirect_raster_without_cpu_selection_upload
#   tabs::viewport_3d::tests::tessera_gpu_driven_view_mode_renders_dag_cull_from_editor_mesh
cargo test -p foreplay-editor --lib tessera_view::tests -- --test-threads=1        # 5 passed (existing flat view)
cargo test -p foreplay-editor --lib tessera_visbuf_view_mode_renders_persistent_editor_view_frame
# 1 passed; prints "tessera visbuf vs legacy: mask_iou=0.99900 depth_p95=0.000013"
```

Capture (writes this directory's receipt + PNGs):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-gpudriven-target \
  cargo run -p foreplay-editor --example tessera_gpu_driven_view_capture -- \
  --out docs/design/tessera-gpu-driven-mainview-v1
```

## 4. Captures / artifacts

| file | role |
|---|---|
| `editor_ui_gpu_driven.png` | 1440×900 headless editor-UI frame in `ViewMode3D::TesseraVisBufGpuDriven` (view mode status tag "Tessera-VisBuf-GPU-driven") |
| `gpu_driven_view.png` | 512×300 GPU-driven viewport frame (the exact 25,100 covered-pixel frame compared to the oracle) |
| `oracle_control.png` | 512×300 CPU-bridge oracle frame from the verification readback selection |
| `legacy_control.png` | 512×300 legacy `UnifiedSceneRenderer` control at the same camera |
| `gpu_driven_depth.png` | GPU-driven reverse-Z depth visualisation |
| `coverage_diff_legacy.png` | GPU-driven vs legacy mask diff (grey both, red only GPU-driven, blue only legacy, black neither) |
| `receipt.json` | authoritative metrics (adapter, dispatch counts, selected/produced, oracle diffs, steady HAL, validation) |
| `receipt.sha256` | receipt digest |
| `manifest.json` | file digests + source files + tests (this directory) |

## 5. Limits / exact missing main-view pieces

1. **One shared DAG geometry per view.** The hierarchical culler traverses one `ClusteredMesh`
   per view; multiple draw items must share identical vertex/index data (they become instances).
   A general editor scene with several distinct meshes returns a visible error in this mode.
   Multi-mesh hierarchy traversal is not implemented.
2. **Presentation copy.** The new mode reuses the editor's CPU presentation readback
   (`ZeroCopyViewportBridge` → `ColorImage` → egui `TextureHandle`); it is not wired to the
   same-device native `egui_wgpu` zero-copy present route that the flat gate host uses.
   It was captured headlessly with an offscreen egui_wgpu UI renderer — no on-screen desktop
   window screenshot.
3. **Hierarchy cull dispatch is static.** `encode_cull` still dispatches the static per-LOD
   frontier capacity (G3r indirect cull is a separate Wave J item). Produce is a static capacity
   grid with GPU early-out; only the SW raster grid is GPU-count indirect. No Hi-Z occlusion in
   the hierarchy cull.
4. **No streaming, no skinning, no GPU-frame-time measurement.** Host encode+submit wall only.
   The sphere's pole-cap winding is inherited from the source primitive (both visbuf and legacy
   cull them).
5. **First integration only.** The scene is the same single 168-triangle editor sphere used by
   the flat gate capture; no 1M-triangle editor scene, no second backend, no T-01 closure. The
   new view mode is opt-in; the editor's normal PBR path and the existing flat TesseraVisBuf
   path are unchanged.
6. Verification readbacks (cull selection, produced work items, frame, composite texture) are
   after the frame loop and steady window and are not part of the draw path.

## 6. Files

| file | change |
|---|---|
| `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` | **new**: `TesseraGpuDrivenScene::from_draw_items` (DAG + identity pool from draw items), `TesseraGpuDrivenViewState` (persistent culler + `new_gpu_driven` renderer + bridge; one-submission `submit_draw`; draw-only steady path; verification readbacks), `gpu_driven_scene_digest`, `gpu_driven_shade_config`, unit tests |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | new `ViewMode3D::TesseraVisBufGpuDriven`; resident fields; `render_tessera_gpu_driven_frame`; `draw_tessera_gpu_driven_viewport`; view-mode combo/pick/label/status wiring; viewport integration test |
| `crates/foreplay-editor/src/lib.rs` | `pub mod tessera_gpu_driven_view` |
| `crates/foreplay-editor/src/main.rs` | `--view-mode` accepts `tessera-gpu-driven` / `gpudriven` / `tesseradag` |
| `crates/foreplay-editor/examples/tessera_gpu_driven_view_capture.rs` | **new**: headless editor-UI capture + verification readbacks + CPU-bridge oracle + legacy control + steady HAL window + `receipt.json`/PNG writer |
| `docs/design/tessera-gpu-driven-mainview-v1/README.md` | this document |
| `docs/design/tessera-gpu-driven-mainview-v1/receipt.json`, `receipt.sha256`, `manifest.json` | measured receipt / digest / manifest |
| `docs/design/tessera-gpu-driven-mainview-v1/*.png` | captures listed above |

Not touched: `nanite_compressed_visbuf.rs`, `nanite_cluster_gpu.rs` (only the existing read-only
`visbuf_selection_source` API is used), `nanite_cluster_codec.rs`, the existing
`tessera_view.rs` flat view.
