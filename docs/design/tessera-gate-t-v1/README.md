# Tessera T-A gate — Wave E G3c: aspect fix, wgpu validation scope, same-device zero-copy present

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave E **G3c Tessera T-A residual** (follows `tessera-main-view-slice-v1`, Wave D G3b)
**Status:** the sphere mask-defect / low-IoU cause is diagnosed and fixed, wgpu `Validation` error
scopes are instrumented and clean, and a same-device zero-copy egui present is demonstrated for the
gate capture host. **`ta_closed = true` for this gate capture; `t01_closed = false`.** The normal
eframe desktop host still uses the labelled CPU presentation copy (separate wgpu devices — §5).

Authority: [`../continuum-tessera-closure-board.md`](../continuum-tessera-closure-board.md) Wave E row
G3c · [`../continuum-tessera-next-wave-brief.md`](../continuum-tessera-next-wave-brief.md) §1 (Gate
for T-A) · Wave D [`../tessera-main-view-slice-v1/README.md`](../tessera-main-view-slice-v1/README.md).
Authoritative values: [`receipt.json`](receipt.json) (after) and
[`before_receipt.json`](before_receipt.json) (Wave D copy, before).

## 1. Diagnosis of the 0.9314 IoU / sphere artifact

### 1.1 The low IoU was a projection-aspect bug, not a codec / UV / material / depth bug

The visbuf render target must be a multiple of 64 pixels wide (the `copy_buffer_to_texture` row
alignment). At the 1440×900 editor window `pbr_viewport_size` returns **480×300**, which the
Tessera view padded to **512×300**. The camera was built with `aspect = rect.width()/rect.height()
= 480/300 = 1.6`, while the 512×300 legacy control (`UnifiedSceneRenderer::render_frame` sets
`active_cam.aspect_ratio = w/h`) is **512/300 = 1.7067**. The raw 512×300 visbuf frame was therefore
horizontally stretched by 512/480 = 1.0667 relative to the 512×300 legacy control. (`painter.image`
painted the 512-wide texture into the 480-wide rect, squeezing it back, so the on-screen editor
image looked right — only the raw capture comparison was wrong.)

Reproduction from the saved captures (CPU projection of the same 168 sphere triangles, pixel-centre
coverage, front faces only):

| projection for the projected sphere triangles | covered | vs legacy mask (25,102 px) | vs visbuf mask |
|---|---:|---:|---:|
| unscaled Wave D `view_proj` (aspect 1.6) | 26,772 | both 25,014 → **IoU 0.93127** (matches receipt 0.93139) | both 26,754 → IoU 0.99933 |
| projection row 0 × 0.9375 (= 1.6 / 1.7067) | 25,102 | both 25,102 → **IoU 1.0 exact** | both 25,007 → IoU 0.93139 (matches Wave D receipt exactly) |

The unscaled projection is the visbuf frame's geometry; the scaled projection equals the legacy
mask pixel-for-pixel. So the Wave D `0.9314` was **not** a cluster-codec, quantisation, UV or
material difference: `hw_clusters_count = 0` (as before), all 168 triangles + both clusters were
rasterised in SW (`sw_clusters_count = 2`, `sw_triangles_count = 168`, `culled_triangles_count =
96`), and the 0.99933 agreement of the visbuf mask with the unscaled projection confirms the
raster path itself. The "dotted holes" are the 95 `only_legacy` boundary pixels that the wrong
aspect creates; they disappear after the fix (`only_legacy` 95 → 19, `only_visbuf` 1747 → 6).

### 1.2 The "fan-shaped artifact" is a source-mesh winding bug, present in both views

The light wedge at the sphere's upper-left is the **north pole cap**. In
`foreplay_polyamour::primitive_uv_sphere(1.0, 12, 8)` the cap triangles
(`[north, v1, v2]`, and the south cap) are wound **inward**: 96 of 168 triangles are back-facing
(24 cap triangles + 72 far-side quads), 72 quads are front-facing. Both renderers cull the caps —
the legacy control's pixel at (160, 100) is the exact clear colour `(108, 111, 130)` — so the
wedge is in **both** images. It is not a Tessera VisBuf artifact. Not fixed here (the primitive is
in `foreplay-polyamour`, outside this slice's editor scope). The sphere's own vertex order was kept
byte-identical; the fix is only the projection/UV presentation below.

### 1.3 Fix (editor viewport)

`crates/foreplay-editor/src/tabs/viewport_3d.rs` — `draw_tessera_visbuf_viewport`:

* after padding `raw_w → width = ceil(raw_w/64)*64`, the camera is built with
  `aspect_ratio = width / height` (the padded target's aspect, the same one the 512×300 legacy
  control uses);
* the padded columns are cropped out on paint: `uv = [0.5*pad_x/width .. 1 − 0.5*pad_x/width]`
  (centred), so the on-screen framing in `rect` is the same as the unpadded view, without the
  former resample.
* Regression guard added to `tessera_visbuf_view_mode_renders_persistent_editor_view_frame`:
  asserts mask IoU ≥ 0.995 and depth p95 ≤ 5.0e-4 against the legacy control (measured below).

### 1.4 Measured before / after (same scene, camera, 512×300, Apple M5)

| metric | Wave D before | Wave E after | change |
|---|---:|---:|---:|
| visbuf covered px | 26,754 | 25,089 | — |
| legacy covered px | 25,102 | 25,102 | — |
| both | 25,007 | 25,083 | — |
| only_visbuf | 1,747 | **6** | −1,741 |
| only_legacy | 95 | **19** | −76 |
| **mask IoU** | **0.931394** | **0.999004** | +0.0676 |
| depth mean abs NDC | 2.628e-4 | **5.617e-6** | ~46.8× better |
| depth p95 abs NDC | 9.081e-4 | **1.270e-5** | ~71.5× better |
| depth max abs NDC | 5.292e-3 | 2.571e-3 | — |
| depth Pearson r | 0.98482 | **0.999946** | — |
| sw_pixels_written | 26,767 | 25,101 | — |
| contested_pixels | 13 | 12 | — |
| sw_clusters / hw_clusters | 2 / 0 | 2 / 0 | unchanged |
| culled_triangles | 96 | 96 | unchanged |

The residual 6 + 19 = 25 mask pixels are silhouette tide differences between the compute SW
rasterizer's subpixel top-left rule and the hardware rasterizer (same triangles; they are
edge-only, compare [`coverage_diff.png`](coverage_diff.png): grey = both, red = visbuf only,
blue = legacy only). Depth is compared over the 25,083 common pixels after decoding the visbuf
reverse-Z float-bit payload as `ndc_z = 1 − f32::from_bits(depth_bits)`.

## 2. wgpu Validation error-scope instrumentation (all clean)

* **Creation** — `TesseraVisBufViewState::new` pushes `wgpu::ErrorFilter::Validation` around
  `HardwareCompressedVisBufRenderer::new(...)` + `ZeroCopyViewportBridge::ensure_target(...)` and
  pops it (`pollster::block_on`); a reported error fails construction. `pollster` moved to
  `[dependencies]` of `foreplay-editor`. Result: `checked = true, error = null`.
* **Render** — `TesseraVisBufViewState::submit_draw` pushes/pops one `Validation` scope around
  `render_and_composite` when `set_validation_scope(true)` (off by default because popping waits
  for the device). The capture enables it after frame 0: `validation_render_scopes = 5`,
  `validation_render_error = null`.
* **Whole loop** — the example pushes one `Validation` scope around the complete headless editor
  UI frame loop (creation + every render): 1 scope popped, `error = null`.
* Receipt block `wgpu_validation_error_scope.clean = true`.

## 3. Same-device zero-copy present (gate-host proven; desktop host blocked)

`crates/foreplay-editor/src/tessera_view.rs` + `viewport_3d.rs`:

* new `TesseraVisBufViewState::render_frame_gpu_only` (same `submit_draw` —
  `render_and_composite` into the bridge texture — **no** `read_texture_rgba8`, no staging buffer,
  no `map_async`, no `device.poll`, no `ctx.load_texture`), counted as
  `zero_copy_present_frames`;
* `Viewport3dResidentState::tessera_native_present_tex: Option<egui::TextureId>` — when a host has
  registered the bridge texture view with an egui-wgpu renderer on the same wgpu device,
  `draw_tessera_visbuf_viewport` paints that native id directly and calls
  `render_tessera_visbuf_frame_gpu_only`. A renderer rebuild clears the id (bridge texture is
  recreated).
* The gate capture (`examples/tessera_gate_t_capture.rs`) creates its `egui_wgpu::Renderer` **on the
  editor's own wgpu device**, registers the bridge texture view with
  `register_native_texture` after frame 0 and sets `tessera_native_present_tex`. Frames 1..5 use
  the zero-copy path: **`zero_copy_present_frames = 5`, `presentation_readbacks = 1`** (frame 0 was
  the warmup that created the view + the one `TextureHandle`). `zero_copy_egui_present = true` in
  the receipt **for this same-device host**.

**Exact blocker in the normal eframe desktop host** (not wired here): eframe's
`CreationContext::wgpu_render_state.device` is a different `wgpu::Device` from
`ForeplayEditorApp::render_device` (`WgpuRenderDevice::new_or_fallback()` builds its own instance
+ adapter + device). wgpu textures cannot be shared across devices by the safe API, and
`WgpuRenderDevice`'s fields are private, so the editor cannot adopt eframe's device without a new
`WgpuRenderDevice` constructor. That host therefore still goes through
`render_frame` → `read_texture_rgba8` → `egui::ColorImage` → `TextureHandle` (one presentation copy
per displayed frame, labelled and counted). Making the desktop host share the device
(`WgpuRenderDevice::from_existing` + register the native texture, or create the egui-wgpu renderer
on the editor device) is the next integration step; it is not claimed.

## 4. T-A gate assessment (Wave E G3c)

Stated tolerance (in the example and the regression test): **mask IoU ≥ 0.995** and
**depth p95 |ΔNDC| ≤ 5.0e-4** against the legacy control. Measured: **IoU 0.999004, p95
1.2696e-5**.

| T-A criterion (brief §1) | evidence | met |
|---|---|---|
| frame visible in the chosen app path | real `ForeplayEditorApp::render_ui` → `tabs::viewport_3d::show` → `ViewMode3D::TesseraVisBuf` → `draw_tessera_visbuf_viewport`; whole editor UI offscreen egui capture 1440×900; no desktop window (`desktop_window_screenshot=false`) | yes |
| real `DeviceType::IntegratedGpu`/`DiscreteGpu` adapter | Apple M5, Metal, IntegratedGpu; capture refuses `Cpu` | yes |
| wgpu error scope clean | creation + 5 per-frame + loop scope popped, all null (§2) | yes |
| actual dispatch counts recorded | clear `[2400,1,1]`, raster `[2,1,1]`, finalize `[1,1,1]`, shade `[64,38,1]`, composite 3 vertices / 1 instance | yes |
| after warmup no new pipeline / no per-frame buffer creation | 1 renderer build across 6 frames; draw path = `render_and_composite` only (queue.write_buffer ×4 + encoder + compute passes + copy_buffer_to_texture + composite render pass + submit; no `create_*`); post-warmup zero-copy presentation makes no staging allocation (presentation_readbacks stays 1) | yes |
| no CPU geometry/vertex readback | draw path makes no geometry readback; only the one `read_back_frame` + one composite verification read after the loop (verification only, not in `render_and_composite`) | yes |
| depth/payload within stated tolerance; non-trivial coverage | IoU 0.999004 ≥ 0.995; depth p95 1.2696e-5 ≤ 5e-4; 25,089 covered px = 16.33 %. Legacy control exposes no payload buffer: payload agreement is represented by the coverage-mask agreement (every covered pixel has a payload) and the output-texture == composite equality check (stated limitation) | yes |
| limits stated in receipt | 2,048-work-item cap, fixed 7-material procedural shader (no texture/normal/UV material binding), no DAG, no culling/streaming/skinning, `mode=2` HW queue unconsumed (`hw_clusters_count=0` here), one fixed scene, no second backend, no frame-time parity | yes |

**`ta_closed = true`** for this gate capture (all rows above). **`t01_closed = false`**: T-A cannot
close T-01 — still owed: a real ≥1M-triangle mesh through a DAG → GPU cull → raster → resolve →
shade → main view, zero steady-state geometry readback, p95 frame-time parity, a second non-Apple
backend or explicit unsupported fallback. Also still open outside T-A: the normal eframe desktop
host's presentation copy (§3), a desktop-window screenshot, and the polyamour pole-cap winding
(§1.2).

**Remaining T-A criteria:** none unmet by the gate capture above. The honest scope qualifiers are
(a) the capture is a headless `app.render_ui` egui frame, not an onscreen desktop screenshot;
(b) same-device zero-copy presentation is proven only where the host's egui-wgpu renderer shares
the editor's device (this capture), not in the stock eframe host.

## 5. What changed (files)

| file | change |
|---|---|
| `crates/foreplay-editor/src/tessera_view.rs` | Validation scope on creation; optional per-frame Validation scope in shared `submit_draw`; `render_frame_gpu_only`; `zero_copy_present_frames`; validation counters/errors |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | padded-aspect camera + centred UV crop; `tessera_native_present_tex`; `render_tessera_visbuf_frame_gpu_only`; viewport test now asserts IoU/depth agreement |
| `crates/foreplay-editor/examples/tessera_gate_t_capture.rs` | new gate capture: same-device egui_wgpu host + `register_native_texture` zero-copy present, validation scopes, coverage mask diff, after receipt; leaves Wave D `tessera_main_view_capture.rs` untouched |
| `crates/foreplay-editor/Cargo.toml` | `pollster` moved from dev-dependencies to dependencies (error-scope pop in lib code) |

## 6. Commands

```sh
# targeted editor tests (log files in this directory)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gate-t-target \
  cargo test -p foreplay-editor --lib tessera_view -- --nocapture
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gate-t-target \
  cargo test -p foreplay-editor --lib tabs::viewport_3d::tests -- --nocapture

# gate-T capture (writes this directory's receipt.json + PNGs)
CARGO_TARGET_DIR=/tmp/foreplay-tessera-gate-t-target \
  cargo run -p foreplay-editor --example tessera_gate_t_capture -- \
  --out docs/design/tessera-gate-t-v1

# evidence in one line (after fix)
# adapter Apple M5 (IntegratedGpu/Metal); 512x300; 6 egui frames; builds 1; rendered 6;
# zero_copy_present_frames 5 / presentation_readbacks 1; IoU 0.999004; depth p95 1.2696e-5;
# validation scopes clean (creation, 5 per-frame, 1 loop); sw 2 clusters / hw 0.
```

Test result: **10 passed, 0 failed** — `tessera_view` 3/3; `tabs::viewport_3d::tests` 5/5 (the view-mode test now prints `tessera visbuf vs legacy: mask_iou=0.99900 depth_p95=0.000013` and asserts the stated tolerance); the two existing editor-lib viewport tests (`wave3b_viewport_3d_pbr_gi_shaded_rendering`, `test_zerocopy_viewport_bridge_and_hardware_gpu_status`) 1/1 each. Logs: `tests-tessera_view.log`, `tests-viewport_3d.log`, `tests-lib-viewport.log`.
See [`manifest.json`](manifest.json) for sha256/bytes of every artifact.

## 7. Captures

| file | role |
|---|---|
| `tessera_view.png` | after: Tessera VisBuf 512×300 (aspect-corrected projection) |
| `legacy_control.png` | legacy `UnifiedSceneRenderer` control 512×300, same camera |
| `visbuf_depth.png` | visbuf depth visualisation (after) |
| `coverage_diff.png` | coverage masks after: grey=both, red=visbuf-only, blue=legacy-only, black=neither (only 6 red / 19 blue edge px remain) |
| `editor_ui_tessera_visbuf.png` | 1440×900 whole editor UI with `ViewMode3D::TesseraVisBuf` |
| `editor_ui_legacy_control.png` | 1440×900 whole editor UI with the legacy `LitPbrAgx` view |
| `before_tessera_view.png`, `before_legacy_control.png`, `before_receipt.json` | copied Wave D before-fix evidence (0.9314 IoU) |
| `receipt.json` | after: adapter, dispatch, validation, zero-copy, coverage/depth, T-A gate booleans |

Not claimed: the source-mesh pole-cap wedge fix (§1.2), a desktop-window screenshot, stock eframe
zero-copy present, any T-01 closure (DAG/1M/streaming/second backend/frame-time parity).

---

## Wave F G3g follow-up (2026-12-21)

The "exact blocker in the normal eframe desktop host" in §3 has since been removed in the editor
host code: the editor now hands its own wgpu instance/adapter/device/queue to eframe through the
public `egui_wgpu::WgpuSetup::Existing` and installs `cc.wgpu_render_state`, so the Tessera bridge
texture view can be registered natively (`register_native_texture`). The deterministic headless
same-device host measures `presentation_readbacks=1`, `zero_copy_present_frames=3` over 4 frames
(capture: 1 / 5 over 6 frames). An actual eframe window was still not opened. See
[`../tessera-eframe-host-v1/README.md`](../tessera-eframe-host-v1/README.md) and its receipt.
The sections above remain the historical Wave E gate-capture record: `zero_copy_egui_present=true`
there means the gate host only, and the `normal_eframe_host: "blocked: ..."` text in the Wave E
receipt describes the state before G3g.
