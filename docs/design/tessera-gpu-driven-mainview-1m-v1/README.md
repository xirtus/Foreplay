# Tessera G3u — 1M-triangle DAG scene through the editor GPU-driven hierarchical VisBuf view (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave K **G3u** — 1M-triangle DAG scene through the editor GPU-driven view
**Status:** a **1,006,560-triangle** displaced-sphere DAG scene now renders through the existing
editor `ViewMode3D::TesseraVisBufGpuDriven` view: the real headless editor UI
(`app.render_ui` → `tabs::viewport_3d::show` → `draw_tessera_gpu_driven_viewport` →
`render_tessera_gpu_driven_frame` → `TesseraGpuDrivenViewState::render_frame`) at a
**1440×900 UI / 512×300 viewport**, Apple M5 / Metal. 6 UI frames (1 empty prime + 5 with the 1M
mesh): **20,971 DAG clusters / 4 LOD** → GPU hierarchy cull **3,787 selected / 480,086 triangles**
→ **3,787 GPU-produced work items**, raster indirect `[3787,1,1]`, **10 compute dispatches/frame**,
**31,027 / 31,027 covered pixels (20.1999 %)** and **0** depth / rgba8 / resolved-identity
mismatches vs the CPU-bridge oracle. Steady state (3 warm-up + 16 measured draw-only frames):
**0 HAL resource delta**. Legacy-control mask IoU **0.999968**.

> **Wave L G3w update (2026-12-22):** the injected-item gap in §5.1 is closed — see
> [`../tessera-gpu-driven-mainview-1m-scene-v1/README.md`](../tessera-gpu-driven-mainview-1m-scene-v1/README.md):
> a persistent `tessera_displaced_sphere` scene node inserted through `EditorCommand::InsertNode`
> before frame 0, drawn through the same view path and surviving ticks plus a forced draw-item
> cache wipe. The original G3u capture/receipt below remain as the Wave K evidence.

Authoritative numbers: [`receipt.json`](receipt.json) (SHA-256 in [`receipt.sha256`](receipt.sha256)).
New source: `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` (procedural 1M scene),
`crates/foreplay-editor/examples/tessera_gpu_driven_view_1m_capture.rs` (capture/receipt).

## 1. What landed

### 1.1 The procedural 1M editor scene (editor view module)

`tessera_gpu_driven_view.rs` gains:

* `TESSERA_GPU_DRIVEN_1M_STACKS = 700`, `..._SLICES = 720`, `..._RADIUS = 5.0`;
* `tessera_gpu_driven_displaced_sphere_draw_item(stacks, slices, radius) -> HardwareDrawItem3D`
  — the deterministic displaced UV-sphere used by the Wave I G3n 1M proof, packed into the same
  `HardwareVertex3D` / `u32` index form the editor viewport's draw-item list carries
  (`(stacks-1)*2*slices` triangles, degenerate pole caps skipped);
* `tessera_gpu_driven_1m_scene_draw_item()` — the default 700×720×5.0 item:
  **1,006,560 triangles / 505,421 vertices / 3,019,680 indices**;
* two tests: a cheap exact-count test (runs in the normal filter) and an ignored release-only
  full-DAG GPU test (below).

The editor view structures are unchanged: `TesseraGpuDrivenScene::from_draw_items`,
`ClusterDagBuilder`, `TesseraDagVisBufSelection` identity pool, `NaniteClusterHierarchyCullerGpu`,
`HardwareCompressedVisBufRenderer::new_gpu_driven` and `TesseraGpuDrivenViewState` are the same
code the 168-triangle G3s view already used. No nanite/visbuf core file was changed for G3u.

### 1.2 How the 1M scene enters the real editor UI path

The new example `tessera_gpu_driven_view_1m_capture.rs`:

1. opens the real `ForeplayEditorApp`, sets `EditorWorkspace::Workspace3D`,
   `ViewMode3D::TesseraVisBufGpuDriven`, the Wave I 1M proof's primary camera (eye `(0,0,58.041)`,
   fov 15°) and the 1440×900 offscreen egui_wgpu UI target;
2. runs **UI frame 0 with an empty scene** to prime
   `Viewport3dResidentState::last_scene_signature` (0 draw items, 0 view builds);
3. injects one `HardwareDrawItem3D` (the 1M displaced sphere) into
   `Viewport3dResidentState::frame_input.draw_items` — the exact list
   `draw_tessera_gpu_driven_viewport` consumes;
4. runs **5 more real editor UI frames**. `sync_scene_into_reusable_input` sees the unchanged
   scene signature with a non-empty draw list and skips, so the 1M item survives; each frame then
   goes through the unmodified `render_tessera_gpu_driven_frame`:
   `gpu_driven_scene_digest` → rebuild once (`TesseraGpuDrivenScene::from_draw_items` →
   20,971-cluster DAG → 45.9 MB identity pool → culler + `new_gpu_driven` renderer) →
   one submission per frame (cull → produce → clear → indirect raster → finalize → indirect HW
   fallback → shade → composite).

The injection is a **capture-level bridge, not a scene-node feature** (see §5).

## 2. Measured — Apple M5 / Metal, 1440×900 UI / 512×300 viewport

### 2.1 Scene / DAG / identity pool

| item | value |
|---|---:|
| editor draw item | 1 (`HardwareDrawItem3D`, identity model matrix) |
| source mesh | **1,006,560 triangles / 505,421 vertices** (700×720 displaced sphere, r 5.0 m) |
| DAG (`ClusterDagBuilder` default) | **20,971 clusters**, **4 LOD** levels: `[7923, 4647, 4276, 4125]` |
| triangles per LOD | `[1006560, 585608, 537980, 518602]` |
| DAG structure | 16,846 edges, 4,125 roots (LOD3), 7,923 leaves (LOD0), max 4 children; `validate_cluster_dag` OK |
| builder diagnostics | groups attempted 11,904; simplified 365; pair fallbacks 3,847; pair fallbacks simplified 2,703; pass-through parents 9,980; parent links 16,846 |
| identity pool | **20,971 headers**, 9,148,200 vertex words, 1,987,308 index words; `HighPrecision16B` + global grid snap `2^-12 m` |
| compressed geometry | **45,884,176 B** vs 141,563,400 B equivalent (**3.0852×**); uncompressed vertex buffer 0 B |
| total cluster triangles over all LODs | 2,648,750 |
| GPU-driven work-item capacity | 20,971 (zeroed at construction, no CPU selection upload) |

### 2.2 Selection / produce (GPU; readbacks only for verification)

| item | value |
|---|---:|
| hierarchy cull dispatches | **4** (one per LOD level; indirect — GPU-written actual workgroups `[68, 35, 33, 65]` = **201**) |
| static cull frontier capacity schedule | LOD3 65, LOD2 67, LOD1 73, LOD0 124 = 329 workgroups |
| nodes visited / frontier lengths | 12,760; `[4314, 2239, 2082, 4125]` |
| selected | **3,787 clusters / 480,086 triangles**, by LOD `[2197, 227, 77, 1286]` |
| GPU-produced work items | **3,787** (`produced_count = selected_count`), overflow 0 |
| raster indirect args | **`[3787, 1, 1]`** (capacity grid `[20971, 1, 1]`) |
| produced == readback visible records | 3,787 / 3,787 slot-for-slot (instance, cluster, zero constants, header triangle count) |
| CPU selected ids uploaded | **0** |

### 2.3 Dispatch ledger (per frame)

| pass | value |
|---|---:|
| hierarchy cull | 4 indirect dispatches, **201** GPU-written workgroups (static capacity 329) |
| work-item produce | 1 dispatch, **328** workgroups (64 threads; static `ceil(20971/64)` capacity grid, GPU early-out) |
| clear | `[2400, 1, 1]` |
| SW raster | **1 indirect**, args `[3787, 1, 1]` |
| finalize | `[1, 1, 1]` |
| HW queue fallback | 1 indirect, args `[0, 0, 1]` (empty queue) |
| shade | `[64, 38, 1]` |
| composite | 3 vertices / 1 instance |
| **total compute dispatches** | **10** (= 4 cull + produce + clear + raster + finalize + HW fallback + shade) |
| culler buffers | 15 buffers, 3,003,968 B |

### 2.4 Oracle and legacy-control comparison

CPU-bridge oracle built only from the verification readback keys (sorted `(instance, cluster)` →
`TesseraDagVisBufSelection::from_dag_selection_with_options` →
`HardwareCompressedVisBufPipeline::execute`); never fed into the editor renderer.

| check | result |
|---|---:|
| covered pixels GPU / oracle | **31,027 / 31,027** (20.1999 % of 512×300) |
| depth mismatch pixels | **0** |
| rgba8 mismatch pixels | **0** |
| resolved-identity mismatch pixels | **0** |
| identity hash (FNV-1a-64) GPU / oracle | `0xc89e5f44120e9c1d` / same |
| depth hash GPU / oracle | `0xc476f487d3e112f7` / same |
| rgba8 hash GPU / oracle | `0x30047b2db2f28cae` / same |
| oracle selected clusters / index count / by LOD | 3,787 / 1,440,258 / `[2197,227,77,1286]` |
| sw clusters / sw triangles equal | true / true |
| raw payload / raw work-item index arrays equal | false / false (GPU atomic slot order differs from sorted oracle order; canonical identity/depth/rgba8 equal) |
| composite texture == visbuf output frame | true |
| legacy control (flat LOD0 `UnifiedSceneRenderer`) mask IoU | **0.999968** (both 31,027; only GPU 0; only legacy 1) |
| legacy depth mean / p95 abs NDC | 4.937e-8 / 1.192e-7 |

### 2.5 Steady state (3 warm-up + 16 measured `render_frame_gpu_only` frames, no readbacks)

| counter | delta |
|---|---:|
| buffers, textures, texture_views | 0, 0, 0 |
| bind_groups, bind_group_layouts | 0, 0 |
| render/compute pipelines, pipeline_layouts, shader_modules | 0, 0, 0, 0 |
| memory_allocations / buffer_memory / texture_memory | 0, 0, 0 |
| command_encoders | 0 |
| **resource delta sum** | **0** |

Host wall around encode+submit for one GPU-driven frame (**not GPU time**), release-profile
receipt: min **0.274 ms**, median **1.206 ms**, p95/max **4.316 ms** over 16 samples.

Build/first-frame facts (host wall, release):
* first UI frame that draws the 1M item (DAG build + identity pool + GPU view creation + frame):
  **5,181.3 ms**; remaining 1M UI frames: **25.03 ms median** (20.71–25.85 ms);
* total capture (app creation through the steady window): **6,205.8 ms**;
* 6 UI frames (1 prime + 5 with the 1M view), 1 persistent view build,
  5 presentation readbacks, 19 draw-only frames;
* wgpu `Validation`: creation scope clean, 23 per-frame scopes clean, whole-loop scope clean.

## 3. Tests run

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-1m-view-target`, 2026-12-22:

```sh
cargo check -p foreplay-editor --lib --example tessera_gpu_driven_view_1m_capture   # green (warnings only)
cargo test --release -p foreplay-editor --lib tessera_gpu_driven -- --test-threads=1
#   5 passed; 1 ignored (the 1M DAG test is the ignored one)
#   gpu_driven_1m_procedural_item_is_exactly_one_million_triangles ... ok   (new)
#   + the 4 existing G3s tests (unchanged) + tabs::viewport_3d::tests::tessera_gpu_driven_view_mode_renders_dag_cull_from_editor_mesh
cargo test --release -p foreplay-editor --lib gpu_driven_1m_editor_view -- --ignored --test-threads=1
#   1 passed in 6.43 s: gpu_driven_1m_editor_view_culls_and_produces_on_gpu
#   (builds the 20,971-cluster DAG + 45.9 MB identity pool, renders one 256x192 frame through
#    TesseraGpuDrivenViewState, checks selected == produced slot-for-slot, overflow 0, raster args)
cargo test --release -p foreplay-editor --lib tessera_view::tests -- --test-threads=1   # 7 passed
```

Capture (writes this directory's receipt + PNGs):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-1m-view-target \
  cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_1m_capture -- \
  --out docs/design/tessera-gpu-driven-mainview-1m-v1
# receipt sha256 cedac828401f09e3aaa122b4209b0b4ed8ff157b437160fbe784e8c355d38bdb
```

## 4. Captures / artifacts

| file | role |
|---|---|
| `editor_ui_gpu_driven_1m.png` | **1440×900** headless editor-UI frame in `ViewMode3D::TesseraVisBufGpuDriven` (status tag "Tessera-VisBuf-GPU-driven") drawing the 1M displaced sphere |
| `gpu_driven_view_1m.png` | **512×300** GPU-driven viewport frame (31,027 covered pixels) compared to the oracle |
| `oracle_control_1m.png` | 512×300 CPU-bridge oracle frame from the verification readback selection |
| `legacy_control_1m.png` | 512×300 legacy `UnifiedSceneRenderer` control at the same camera (LOD0) |
| `gpu_driven_depth_1m.png` | GPU-driven reverse-Z depth visualisation |
| `receipt.json` / `receipt.sha256` | authoritative metrics / digest |
| `manifest.json` | file digests, source hashes, tests, commands |

## 5. Limits / exact missing live-UI pieces

1. **No scene-node source for the 1M mesh.** The capture injects the
   `HardwareDrawItem3D` into `Viewport3dResidentState::frame_input.draw_items`; no scene node
   resolves to `tessera_gpu_driven_1m_scene_draw_item()` through
   `viewport_3d::resolve_node_tri_mesh`, so a user cannot add it from the scene tree yet. A
   scene sync (any state/signature change, e.g. a ticking editor scene) rebuilds `draw_items`
   from scene nodes and drops the injected item. The 5 UI frames here reproduce the real draw
   path (viewport show → GPU-driven draw → state → cull → produce → visbuf) but not persistent
   live editing of a 1M scene.
2. **First-frame cost.** The 1M `ClusterDagBuilder` + 45.9 MB identity pool build runs inside
   the first UI frame that draws the item (**~5.2 s** here, release) and blocks the editor UI;
   the full 1M DAG test / capture are release-only.
3. **Per-frame hashing.** `gpu_driven_scene_digest` hashes all 505,421 vertices and 3,019,680
   indices (20 MB) each frame to decide whether to rebuild (remaining 1M UI frames ~25 ms).
4. **One shared DAG geometry per view** — multi-mesh hierarchy traversal is not implemented by
   `NaniteClusterHierarchyCullerGpu`.
5. **Headless egui_wgpu UI capture** — no on-screen desktop window was opened/screenshotted.
   Presentation still uses the editor's CPU presentation copy (bridge texture → `ColorImage` →
   egui `TextureHandle`); zero-copy egui present is not wired for this mode.
6. **Dispatch path unchanged from G3s**: hierarchy cull is one indirect dispatch per LOD (GPU
   workgroups 201 here), produce uses a static capacity grid with GPU early-out, only the SW
   raster dispatch is GPU-count indirect. **Hi-Z is not bound/enabled in this editor view**
   (`NaniteClusterHierarchyCullerGpu::bind_hiz` is opt-in and the view does not call it).
   No streaming, no skinning, no GPU frame-time measurement (host wall only).
7. Verification readbacks (cull selection, produced work items, frame, composite texture) happen
   after the frame loop and steady window; not part of the draw path.
8. `t01_closed = false` — this is the G3u 1M view-scene gate, not full T-01 closure.

## 6. Files

| file | change |
|---|---|
| `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` | + 1M procedural displaced-sphere editor `HardwareDrawItem3D` generator + constants + 2 tests (1 cheap, 1 ignored release 1M DAG GPU test) |
| `crates/foreplay-editor/examples/tessera_gpu_driven_view_1m_capture.rs` | **new**: 1440×900 headless editor-UI capture of the 1M scene, steady HAL window, verification readbacks, CPU-bridge oracle, legacy control, `receipt.json`/PNG writer |
| `docs/design/tessera-gpu-driven-mainview-1m-v1/README.md` | this document |
| `docs/design/tessera-gpu-driven-mainview-1m-v1/receipt.json`, `receipt.sha256`, `manifest.json` | measured receipt / digest / manifest |
| `docs/design/tessera-gpu-driven-mainview-1m-v1/*.png` | captures listed above |

Not touched by G3u: `nanite_compressed_visbuf.rs`, `nanite_cluster_gpu.rs`,
`nanite_cluster_codec.rs`, `tabs/viewport_3d.rs`, the existing G3s example and flat
`tessera_view.rs`.
