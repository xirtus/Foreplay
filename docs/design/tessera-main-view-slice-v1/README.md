# Tessera main-view slice — Wave D G3b: editor `ViewMode3D::TesseraVisBuf`

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave D **G3b Tessera main-view** (follows Wave C `tessera-gpu-first-slice-v1`)
**Status:** the editor 3D viewport now has a real `Tessera VisBuf` view mode that draws the
viewport scene through the persistent, GPU-resident `HardwareCompressedVisBufRenderer`; an
app-view capture with a legacy control and receipt exists. **T-A gate NOT closed; T-01 NOT closed.**
This document records one slice and its exact limits, not a closure claim.

Authority: [`../continuum-tessera-closure-board.md`](../continuum-tessera-closure-board.md) (Wave D
row G3b) · [`../continuum-tessera-next-wave-brief.md`](../continuum-tessera-next-wave-brief.md) §1
· Wave C slice [`../tessera-gpu-first-slice-v1/README.md`](../tessera-gpu-first-slice-v1/README.md).

## 1. What landed

### `crates/foreplay-editor/src/tessera_view.rs` (new)

* **`TesseraVisBufScene::from_draw_items`** — chunks the editor viewport's existing
  `HardwareDrawItem3D` list (the same list `UnifiedSceneRenderer` consumes) into attribute-bearing
  `PackedClusterPool` clusters (`ClusterVertexProfile::Full12B`, ≤128 tris / ≤256 verts per
  cluster, `MAT_DEFAULT` constant material, one `GpuVisBufInstance` per draw item with that item's
  `model_matrix` / albedo / roughness / metallic / emission). It **fails closed** on an empty scene
  or when the 2,048 `MAX_COMPRESSED_WORK_ITEMS` cap would be exceeded — it never silently drops
  geometry.
* **`scene_digest(draw_items, width, height)`** — hash of the CPU-side draw items + viewport size,
  used to decide when the persistent renderer must be rebuilt. Not a GPU readback.
* **`TesseraVisBufViewState`** — one persistent `HardwareCompressedVisBufRenderer` plus the
  editor's existing `ZeroCopyViewportBridge` target (`Rgba8Unorm`, `ensure_target(width, height)`).
  * `render_frame(...)` = `HardwareCompressedVisBufRenderer::render_and_composite` into the bridge
    texture (uniform writes → clear → SW raster → finalize → shade → `copy_buffer_to_texture` →
    fullscreen composite), then the **separately counted presentation copy** that feeds the
    editor's egui `TextureHandle`.
  * `verification_snapshot(...)` = the **verification-only** `read_back_frame` (depth / payload /
    routing counters). Never called from the view-mode draw path.
  * telemetry: `frames_rendered`, `presentation_readbacks`, `last_dispatch`, `counts`,
    `vram_stats`, `adapter_name`, `last_submit_ms`.
* Unit tests (3): chunking/instance binding, fail-closed empty/off-cap, and
  persistent-view dispatch/verify (`tessera_view::tests`).

### `crates/foreplay-editor/src/tabs/viewport_3d.rs`

* New **`ViewMode3D::TesseraVisBuf`**, listed in the real view-mode combo as
  **“Tessera VisBuf (GPU compressed)”**.
* `show()` → `draw_tessera_visbuf_viewport(app, painter, rect)` when that mode is selected: derives
  the same camera as `draw_pbr_agx_viewport`, asks `pbr_viewport_size`, rounds the width up to the
  renderer's required 64-pixel row alignment (480 → 512 at this window), calls
  `render_tessera_visbuf_frame`, uploads the composed frame to `tessera_view_tex` and paints it
  over the viewport rect.
* **`Viewport3dResidentState::render_tessera_visbuf_frame`** — syncs the viewport scene
  (`sync_scene_into_reusable_input`) into `frame_input.draw_items`, rebuilds the persistent
  renderer only when the digest or size changed, renders. State lives with the resident viewport
  state inside the egui context, so it survives frames.
* **`Viewport3dResidentState::render_legacy_control_frame`** — the legacy control API: runs the
  viewport's existing uncompressed `UnifiedSceneRenderer` at the same camera/dimensions and returns
  `ViewportLegacyControlFrame { rgba8, depth_ndc, used_hardware_gpu }`.
* `pub fn with_viewport_resident_state(ctx, device, f)` — accessor used by the capture example.
* `ViewMode3D::TesseraVisBuf` is treated like `LitPbrAgx` for scene labels/picking; grid and node
  bounding boxes are suppressed for it. The status bar shows `Tessera-VisBuf`.
* New integration test: `tessera_visbuf_view_mode_renders_persistent_editor_view_frame`.

### `crates/foreplay-editor/examples/tessera_main_view_capture.rs` (new)

Builds a real `ForeplayEditorApp`, inserts a real Polyamour primitive mesh node
(`MeshInstance3D`, `polyamour_primitive = Sphere`) with `EditorCommand::InsertNode`, sets the editor
camera and `app.view_mode_3d = ViewMode3D::TesseraVisBuf`, then runs **`app.render_ui`** (the real
editor UI) for 6 headless egui frames in **one `egui::Context`**. It rasterizes the whole editor UI
offscreen with `egui_wgpu` (same pattern as the existing `examples/wc_capture.rs`) and saves that
editor screenshot, the raw view frame, the legacy control, a depth visualisation and
`receipt.json`. One verification-only `read_back_frame` snapshot is taken after the frame loop.
Finally it switches to `ViewMode3D::LitPbrAgx`, draws one more editor UI frame, and saves the
legacy whole-editor screenshot.

Other touched files: `crates/foreplay-editor/src/lib.rs` (`pub mod tessera_view;`),
`crates/foreplay-editor/Cargo.toml` (dev-dependencies `pollster`, `sha2 = "0.10"` for the example).

## 2. The chosen view path, and the presentation boundary (honest)

**Chosen path:** the production editor 3D viewport (`tabs::viewport_3d::show`) → the view-mode
combo → `ViewMode3D::TesseraVisBuf` → `draw_tessera_visbuf_viewport` →
`Viewport3dResidentState::render_tessera_visbuf_frame` →
`TesseraVisBufViewState::render_frame` → `HardwareCompressedVisBufRenderer::render_and_composite`
into the `ZeroCopyViewportBridge` texture. The scene input is the viewport's
`frame_input.draw_items`, i.e. exactly what the legacy `UnifiedSceneRenderer` receives.

**What it is not:**

* **Not a desktop-window screenshot.** No window was opened. The capture runs the real
  `app.render_ui` + the real dock/viewport path inside a headless egui frame and rasterizes the
  full editor UI with `egui_wgpu` (the repository's existing `wc_capture` pattern). The saved
  `editor_ui_tessera_visbuf.png` is that editor screen.
* **Not a GPU zero-copy egui present.** The editor owns its own `WgpuRenderDevice`
  (`ForeplayEditorApp::render_device`, a separate wgpu `Device`), while eframe's
  `egui_wgpu::RenderState` has a different device. A wgpu texture cannot be shared between two
  devices, so the `ZeroCopyViewportBridge` texture cannot be registered with the eframe egui-wgpu
  renderer (and the editor's existing `LitPbrAgx` viewport does not do this either: it uploads
  `rgba8` via `ctx.load_texture`). The chosen view therefore follows the **editor's existing
  presentation route**: after `render_and_composite` submits, one presentation copy
  (`copy_texture_to_buffer` + `map_async` + `device.poll`) reads the composed texture for
  `egui::ColorImage` → `TextureHandle`. This is counted separately from the draw path (see §4).
  `zero_copy_egui_present = false` in the receipt. Making the egui-wgpu renderer and the editor
  viewport share one device is the next integration step and was not attempted here.
* **Not the Polyamour tab closure.** `polyamour_model.rs`'s empty
  `render_3d_into_native_texture(|_pass| {})` closure was deliberately left unchanged: that tab
  displays a CPU path-traced preview (`cached_tex`), and its `ZeroCopyViewportBridge` has no
  allocated texture and is never registered with egui. The chosen view is the 3D viewport mode.
  `megawave_runtime.rs` was not touched either.

## 3. Measured result

Authoritative values: [`receipt.json`](receipt.json). Run 2026-12-21 on this host,
`CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target`.

* **Adapter / device:** `Apple M5`, backend `Metal`, `device_type = IntegratedGpu`,
  `is_hardware_accelerated_report = true`. The capture refuses a `DeviceType::Cpu` adapter.
  (A wgpu validation error scope is not instrumented in the example — the draw path is the same
  Wave C `render_and_composite` whose tests push error scopes.)
* **Window / frames:** 1440×900 editor UI, **6 egui frames in one Context**, **1 renderer build**,
  **6 frames rendered** (5 steady-state after the first). View size **512×300** (pbr 480×300 rounded
  to the 64-pixel aligned width).
* **Scene:** one `MeshInstance3D` node with `polyamour_primitive = Sphere`
  (`foreplay_polyamour::primitive_uv_sphere(1.0, 12, 8)` via
  `viewport_3d::resolve_node_hardware_draw_item`); 168 triangles, 504 source vertices, one
  `draw_item`, one instance; editor default directional light (1 light in the frame input);
  scene digest `0xd63141284e6da759`.
* **Clusters:** 168 tris → **2 clusters** (504 cluster vertices), 1 instance;
  compressed geometry **6,684 B** vs 26,208 B equivalent uncompressed (**3.92×**),
  `uncompressed_vertex_buffer_bytes = 0`.
* **Dispatch grids (actual `dispatch_counts`):** clear `[2400, 1, 1]`, raster `[2, 1, 1]`,
  finalize `[1, 1, 1]`, shade `[64, 38, 1]`, composite **3 vertices / 1 instance**.
* **Routing counters (per frame after header reset):** `sw_clusters_count = 2`,
  `sw_triangles_count = 168`, `sw_pixels_written = 26,767`, `culled_triangles_count = 96`,
  `contested_pixels_count = 13`, **`hw_clusters_count = 0`**, `hw_triangles_count = 0`,
  `hw_queue_overflow_count = 0`, `hw_cluster_queue_len = 0`.
* **Coverage vs legacy (same camera, same 512×300):** visbuf 26,754 px (17.42 %), legacy 25,102 px,
  both 25,007, only-visbuf **1,747**, only-legacy 95, **mask IoU 0.9314**.
* **Depth agreement:** mean abs 2.628e-4, p95 **9.081e-4**, max 5.292e-3, Pearson r 0.98482
  (25,007 compared px; `ndc_z = 1 − f32::from_bits(depth_bits)`).
* **Composite == output texture:** true (`snapshot.to_rgba8_bytes() == last_frame_rgba`).
* **CPU submit** of the last frame: 12.94 ms — plain CPU submit timing, **not** GPU frame-time or
  parity evidence. `ui_frame_ms` in the receipt is the whole headless egui frame in a debug build
  and is not a performance measurement.
* Files: see [`manifest.json`](manifest.json) for sha256 + bytes of every artifact.

### Visible image quality note (not hidden)

This sphere/camera has lower mask agreement than the Wave C beech proof (**0.9314** vs 0.99929):
`only_visbuf = 1,747` pixels (visbuf reports coverage where the legacy control does not), and the
visbuf frame shows a light fan-shaped region at the sphere's upper-left plus dotted single-pixel
holes in the shaded sphere (the legacy control has no dotted holes and its torn-highlight wedge
shades differently). No `mode = 2` work items were counted (`hw_clusters_count = 0`), so this is a
compressed-visibility raster/shade output difference, not the unconsumed HW queue. It was **not
diagnosed in this slice** and no T-A tolerance gate is claimed; it is recorded as an open defect.

## 4. Readback truth (draw path vs presentation vs verification)

| Step | When | Staging / map_async | Accounting |
|---|---|---|---|
| `HardwareCompressedVisBufRenderer::render_and_composite` | draw path, every frame | **0 / 0** | Wave C code path: `queue.write_buffer` ×4 (routing header reset + raster/shade/lights uniforms) → `create_command_encoder` → clear / raster / finalize / shade compute passes → `copy_buffer_to_texture` → composite render pass → `submit`. No buffer/texture/bind-group/pipeline creation. |
| `read_texture_rgba8` (presentation copy) | after the draw submission, every displayed frame | **1 staging buffer + 1 `map_async` + 1 poll / frame** (6 total) | Feeds the editor's existing `egui::ColorImage` → `ctx.load_texture` → `TextureHandle` upload. **Not** the draw path; the existing editor route for every view mode. |
| `read_back_frame` (verification snapshot) | once after the UI frame loop | staging depth/payload/routing allocations + 4 maps | Verification only; supplies depth / routing counters for the receipt. Not in the view-mode draw path. |

* No steady-state pipeline / bind group / buffer creation **in the draw path** after the first
  frame (1 renderer build across 6 egui frames). The presentation copy does allocate its staging
  buffer per displayed frame (outside the draw path) — stated in `steady_state.note`.
* New command encoder per frame remains (Wave C). `routing_header_reset_per_frame = true`.

## 5. What this closes and what it does not

**Advanced:** the editor 3D viewport is now a real consumer of `HardwareCompressedVisBufRenderer`
(the Wave C proof was headless), with a view-mode entry in the production UI, an app-view capture
of the whole editor UI, a legacy `UnifiedSceneRenderer` control from the same camera and a receipt
with actual dispatch/readback facts.

**Not closed (receipt `ta_closed=false`, `t01_closed=false`):**

1. No GPU zero-copy present: one presentation copy per frame (`zero_copy_egui_present=false`); the
   egui-wgpu renderer and the editor viewport use separate wgpu devices.
2. T-A gate not met as a formal gate: coverage/depth agreement is measured, not tolerance-gated;
   the sphere capture has the visual/mask defect above.
3. No DAG, GPU culling, streaming, skinning; 2,048-work-item cap (≤262,144 tris); one fixed
   procedural 7-material shade with no texture/normal/UV material binding; one fixed scene.
4. `mode = 2` (near-plane / >120 px) triangles are only counted in `hw_cluster_queue`, never
   consumed (0 here).
5. No 1M-triangle gate, no second backend (Metal only), no frame-time parity; the headless
   egui capture runs in a debug build and is not a performance measurement.
6. No desktop window screenshot; the editor frame is a headless `app.render_ui` + `egui_wgpu`
   offscreen capture.
7. `polyamour_model.rs`'s empty native-texture closure and the player megawave plan are untouched
   (not the chosen view).

## 6. Commands

```sh
# unit tests for the new editor module (3 tests)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo test -p foreplay-editor --lib tessera_view -- --nocapture

# the whole viewport_3d test module (includes the new view-mode integration test)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo test -p foreplay-editor --lib tabs::viewport_3d::tests -- --nocapture

# existing editor-lib viewport / zero-copy tests touched by the viewport change (2 tests)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo test -p foreplay-editor --lib tests::wave3b_viewport_3d_pbr_gi_shaded_rendering -- --nocapture
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo test -p foreplay-editor --lib tests::test_zerocopy_viewport_bridge_and_hardware_gpu_status -- --nocapture

# type checks
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target cargo check -p foreplay-editor --lib
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo check -p foreplay-editor --example tessera_main_view_capture

# capture + receipt (writes docs/design/tessera-main-view-slice-v1)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-target \
  cargo run -p foreplay-editor --example tessera_main_view_capture -- \
  --out docs/design/tessera-main-view-slice-v1
```

Test results: **10 passed, 0 failed** — `tessera_view` 3/3; `tabs::viewport_3d::tests` 5/5
(4 pre-existing + the new view-mode test); the two existing editor-lib viewport tests 1/1 each.
Logs: [`tests-tessera_view.log`](tests-tessera_view.log),
[`tests-viewport_3d.log`](tests-viewport_3d.log),
[`tests-lib-viewport.log`](tests-lib-viewport.log) (see `manifest.json` for digests).
One test fix was needed during this pass: the new test loop now clears the returned
`egui::FullOutput::textures_delta` (epaint asserts on dropped unapplied deltas) like
`run_headless_frame` does.

## 7. Files

| File | Role |
|---|---|
| `crates/foreplay-editor/src/tessera_view.rs` | new scene chunking + persistent `TesseraVisBufViewState` + tests |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | `ViewMode3D::TesseraVisBuf`, draw function, view state, legacy control frame, test |
| `crates/foreplay-editor/examples/tessera_main_view_capture.rs` | headless editor UI capture + legacy control + receipt |
| `crates/foreplay-editor/src/lib.rs`, `crates/foreplay-editor/Cargo.toml` | module export; dev-deps pollster/sha2 |
| `editor_ui_tessera_visbuf.png` | whole editor UI (1440×900) with the Tessera VisBuf view mode showing the sphere |
| `editor_ui_legacy_control.png` | same editor UI with `ViewMode3D::LitPbrAgx` (legacy UnifiedSceneRenderer) |
| `tessera_view.png` | raw Tessera VisBuf composed frame (512×300) |
| `legacy_control.png` | legacy UnifiedSceneRenderer control frame (512×300, same camera) |
| `visbuf_depth.png` | depth visualisation from the verification snapshot |
| `receipt.json` | adapter, dispatch, routing, coverage/depth, readback truth |
| `README.md`, `manifest.json` | this document; sha256/size manifest |
