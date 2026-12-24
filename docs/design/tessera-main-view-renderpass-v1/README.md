# Wave K G3v — opt-in hardware `RenderPass` consumer in the real editor TesseraVisBuf view

## Problem

Wave J G3p added a real graphics `RenderPass` consumer for the mode-2 `hw_cluster_queue`
(`HwQueueConsumerMode::RenderPass`: vertex pulling, `draw_indirect` from GPU-built args,
`R32Uint` coverage attachments + `Depth32Float`, merge compute), but it was opt-in only:
all default constructors and the editor's production `ViewMode3D::TesseraVisBuf` view still
used the G3j `ComputeFallback`. G3v wires the opt-in consumer into the real editor view.

No changes were made to `foreplay-render` (the renderer already supported
`HardwareCompressedVisBufRenderer::enable_hw_render_pass` for both uploaded and GPU-driven
renderers).

## What changed

### `crates/foreplay-editor/src/tessera_view.rs`

`TesseraVisBufViewState` (the persistent view owned by the editor viewport) gains:

```rust
pub fn hw_queue_consumer(&self) -> HwQueueConsumerMode;
pub fn enable_hw_render_pass(&mut self, device: &WgpuRenderDevice) -> Result<(), String>;
pub fn disable_hw_render_pass(&mut self);
pub fn set_hw_queue_consumer(&mut self, device: &WgpuRenderDevice,
                             mode: HwQueueConsumerMode) -> Result<(), String>;
pub fn new_with_hw_consumer(device, scene, width, height, scene_digest,
                            hw_consumer: HwQueueConsumerMode) -> Result<Self, String>;
```

* `new()` is unchanged → `ComputeFallback`, so every existing caller/test behaves and renders
  exactly as before.
* `set_hw_queue_consumer(device, RenderPass)` calls the renderer's one-time
  `enable_hw_render_pass` (wrapped in a wgpu Validation error scope); steady-state frames then
  use the same `render_and_composite` / `render_frame_gpu_only` draw path, with the RenderPass
  consumer selected inside `HardwareCompressedVisBufRenderer::render_and_composite`.
* `disable_hw_render_pass` returns to the compute fallback (also updating `last_dispatch`).

### `crates/foreplay-editor/src/tabs/viewport_3d.rs`

* `Viewport3dResidentState::tessera_hw_consumer: HwQueueConsumerMode` — the public per-view
  opt-in config. It is applied by `render_tessera_visbuf_frame_impl` on the next frame
  (`view.set_hw_queue_consumer(device, self.tessera_hw_consumer)`), so it also survives view
  rebuilds (scene digest / size changes) and both presentation routes (`render_frame` and
  `render_frame_gpu_only` / zero-copy host present).
* `FOREPLAY_TESSERA_HW_RENDER_PASS` — opt-in environment flag read by
  `Viewport3dResidentState::new` via `tessera_hw_consumer_from_env()`.
  Truthy (case-insensitive, whitespace-trimmed): `1`, `true`, `on`, `yes`, `renderpass`,
  `render-pass`, `render_pass`. **Unset or anything else → `ComputeFallback`** (the default).
  `parse_tessera_hw_consumer_flag(&str)` is the pure parser.
* Scope: `ViewMode3D::TesseraVisBuf` only. The GPU-driven view mode (`TesseraVisBufGpuDriven`)
  is not changed.

### `crates/foreplay-editor/examples/tessera_main_view_renderpass_capture.rs` (new)

Headless editor-UI proof: builds real `ForeplayEditorApp`s with real Polyamour mesh nodes,
sets `ViewMode3D::TesseraVisBuf`, sets `Viewport3dResidentState::tessera_hw_consumer` before the
first frame, runs the actual editor UI (`app.render_ui`) for 6 headless egui frames per run
(one fresh `egui::Context` per run), rasterizes the whole UI offscreen with `egui_wgpu`, then
takes (verification-only) snapshots and legacy controls.

Two scenes × two consumers (`RenderPass`, `ComputeFallback`), fresh app per run:

* `gate_sphere_168` — the Wave D gate scene: one Polyamour `Sphere` node at origin
  (168 triangles → 2 editor chunks).
* `mode2_ground_plane` — the same sphere plus a large `Plane` node (position y=-1.05,
  scale [3,1,3]): its two triangles exceed the editor's
  `TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX = 120` SW limit and are routed to the mode-2
  `hw_cluster_queue`.

The example also runs a steady-state window after the UI loop: 3 warmup frames + 16 measured
frames of the production draw entry `Viewport3dResidentState::render_tessera_visbuf_frame_gpu_only`
(GPU-only, no CPU presentation copy, no readback, validation scope off), with
`device.get_internal_counters().hal` deltas before/after.

### Run

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-renderpass-target \
  cargo run -p foreplay-editor --example tessera_main_view_renderpass_capture -- \
    --out docs/design/tessera-main-view-renderpass-v1
```

All 57 checks pass (`all_checks_pass: true` in `receipt.json`), Apple M5 / Metal, IntegratedGpu.

### Enable in the editor

```sh
FOREPLAY_TESSERA_HW_RENDER_PASS=1 cargo run -p foreplay-editor -- --gui
# or from code, before the view is first drawn:
#   with_viewport_resident_state(ctx, device, |s| s.tessera_hw_consumer = HwQueueConsumerMode::RenderPass);
```

Default (unset flag): `ComputeFallback` — unchanged behavior.

## Measured results (`receipt.json`)

View target 512×300 (headless editor window 1440×900, 6 UI frames per run).

| metric | gate_sphere_168 | mode2_ground_plane |
|---|---|---|
| draw items / instances / clusters / triangles | 1 / 1 / 2 / 168 | 2 / 2 / 3 / 170 |
| RenderPass routing `hw_clusters_count` / `hw_triangles_count` | 0 / 0 | 1 / 2 |
| ComputeFallback routing `hw_clusters_count` | 0 | 1 |
| RenderPass dispatch | `hw_render_pass_indirect=true`, `draw_indirect_calls=1`, `hw_fallback_indirect=false` | same |
| RenderPass `hw_indirect_args` (vertex, instance) | 384, 0 | 384, 1 |
| RenderPass `hw_queue_counters` (consumed / considered / rasterized / pixels_written) | 0 / 0 / 0 / 0 | 1 / 2 / 2 / 67227 |
| ComputeFallback `hw_fallback_dispatch` | [0, 0, 1] | [1, 1, 1] (`pixels_written` 67228) |
| frame output `hw_consumer` | RenderPass / ComputeFallback | RenderPass / ComputeFallback |
| RenderPass vs ComputeFallback mask IoU | **1.0** (25089 common, bit-identical arrays) | **0.99998917** (92316 common, 1 fallback-only px) |
| depth abs mean / p95 / max (common px) | 0 / 0 / 0 | 4.99e-8 / 1.79e-7 / 4.17e-7 |
| payload / work-item / rgba equal on common | 25089 / 25089 / 25089 | 92316 / 92316 / 92316 |
| RenderPass vs legacy `UnifiedSceneRenderer` mask IoU / depth p95 | 0.9990043 / 1.27e-5 | 0.99989168 / 7.87e-6 |
| ComputeFallback vs legacy mask IoU / depth p95 | 0.9990043 / 1.27e-5 | 0.99988085 / 7.87e-6 |
| steady HAL resource delta sum (3 warmup + 16 frames), RenderPass / ComputeFallback | **0 / 0** | **0 / 0** |
| persistent view builds across the 6 UI frames (both consumers) | 1 | 1 |
| wgpu Validation (creation scope + 5 per-frame render scopes per run) | clean (`None`) | clean (`None`) |

* Gate scene, no mode-2 work: RenderPass is selected (`hw_render_pass_indirect=true`), but
  `instance_count=0` and every frame output array is **bit-identical** to the compute fallback
  (`depth_bits`, `payloads`, `work_item_indices`, `rgba8` all equal).
* Mode-2 scene: the ground-plane cluster goes through the real graphics `RenderPass`
  (`draw_indirect`, vertex pulling, merge), 2 triangles → 67,227 pixels written; the fallback
  writes 67,228 (one extra boundary pixel). Common pixels agree on payload, work-item identity
  and colour; depth differs only within 4.2e-7 NDC (hardware coverage vs per-pixel ray test).
* Steady-state allocation delta is all zero in both consumers (all HAL fields 0; the measured
  window runs the production draw entry with no presentation copy).
* `readback` and capture artifacts: `gate_sphere_168_*`, `mode2_ground_plane_*` PNGs plus
  `*_coverage_diff_render_pass_vs_compute_fallback.png` /
  `*_coverage_diff_render_pass_vs_legacy.png` (`files` in the receipt with SHA-256).
  Editor-UI screenshots: `*_editor_ui.png`, `*_legacy_editor_ui.png`.

## Tests

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-mainview-renderpass-target \
  cargo test -p foreplay-editor --lib tessera -- --nocapture
# 17 passed; 0 failed; 1 ignored (pre-existing release-only 1M DAG test)
```

New tests (all pass):

* `tessera_view::tests::view_state_hw_render_pass_consumer_is_opt_in_and_matches_compute_fallback`
  — default is `ComputeFallback`; enable → `RenderPass`, dispatch flags, `hw_consumer`,
  `hw_fallback_dispatch == [0,0,0]`, consumed queue, same routing/indirect/queue, per-pixel
  parity metrics, disable → back to fallback.
* `tessera_view::tests::view_state_render_pass_without_mode2_clusters_is_bit_identical`
  — `new_with_hw_consumer(..., RenderPass)` on a small cube (`hw_clusters_count == 0`):
  rgba/depth/payload/work-item arrays and indirect args/queue identical to fallback.
* `tabs::viewport_3d::tests::tessera_hw_render_pass_flag_is_opt_in` — env-flag parser truthy/falsy.
* `tabs::viewport_3d::tests::tessera_visbuf_view_mode_applies_opt_in_render_pass_consumer`
  — real `ViewMode3D::TesseraVisBuf` UI path with sphere+ground-plane: one persistent view,
  RenderPass dispatch/consumer, consumed mode-2 queue, then toggle back to `ComputeFallback`
  through the same field with no rebuild and `hw_fallback_dispatch` used again.

Existing regressions re-run and passing: `tessera_visbuf_view_mode_renders_persistent_editor_view_frame`,
`tessera_gpu_driven_view_mode_renders_dag_cull_from_editor_mesh`, the tessera_view state tests,
the eframe-host zero-copy test, and the GPU-driven view tests.

## Limits

* Headless `egui` UI rasterization capture (same method as the Wave D / Wave J editor captures);
  no on-screen desktop-window screenshot, no GPU zero-copy eframe present proof.
* Small synthetic scenes (168-tri gate sphere; sphere + 2-triangle ground plane) chosen to
  trigger the SW extent limit in the real editor view path — not a scene coverage or
  1M-triangle claim. T-01 remains open.
* RenderPass vs ComputeFallback are different rasterization models, so boundary parity is a
  measured tolerance (one fallback-only pixel on the mode-2 scene), not universal bit-exactness.
* Steady-state HAL window uses `render_tessera_visbuf_frame_gpu_only` (production view entry,
  draw-only); the existing per-displayed-frame CPU presentation copy in the headless UI path
  still allocates its staging buffer outside the draw path. No GPU frame-time claim.
* Only Apple M5 / Metal was run. The GPU-driven view mode, Hi-Z, streaming, 1M view, multi-mesh
  hierarchies, skinning and frame-time parity are not touched or claimed by this slice.
  wgpu Validation scopes are capture-only instrumentation (off in the default view).
* Defaults unchanged: without the flag/field the editor view is still `ComputeFallback`.
