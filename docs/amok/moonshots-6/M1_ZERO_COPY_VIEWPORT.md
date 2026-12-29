# M1 — Zero-Copy Editor Viewport (`viewport_3d.rs`)

## Summary

All three `existing.set(color_img, ...)` sites in
[`crates/foreplay-editor/src/tabs/viewport_3d.rs`](../../../crates/foreplay-editor/src/tabs/viewport_3d.rs)
already have live GPU-resident `Rgba8Unorm` textures (`u_ldr` or `ZeroCopyViewportBridge`), and
`ForeplayEditorApp::tessera_egui_wgpu_host: Option<eframe::egui_wgpu::RenderState>` is already
installed on the **exact same** `wgpu::Instance` and `wgpu::Device` in the stock `eframe` window
(`crates/foreplay-editor/src/main.rs:1723`, `crates/foreplay-editor/src/tessera_eframe_host.rs`).

Zero new crate dependencies, zero `unsafe`, zero globals, and zero signature changes outside
`viewport_3d.rs` were needed.

## Ground Truth per `existing.set` Site

| # | Original line | View mode / function | Live GPU texture? | Prior live-window behavior | Status after M1 |
|---|---------------|----------------------|-------------------|----------------------------|-----------------|
| 1 | `viewport_3d.rs:2788` | `ViewMode3D::LitPbrAgx` (`draw_pbr_agx_viewport`) | **Yes** — `UnifiedSceneRenderer` writes `u_ldr` (`Rgba8Unorm`, `unified_pipeline.rs:6492`) and already supports `render_frame_zero_copy(..., Some(&mut bridge))` (`unified_pipeline.rs:3909`, `6862-6885`). | Called `render_viewport_frame` (`BlockingCapture` on first/resize frame, `AsyncStagingRing` steady-state), doing GPU→CPU staging readback + `rgba_scratch` copy + `ColorImage` + `existing.set` every frame even when `tessera_egui_wgpu_host` was installed. | **FIXED (zero-copy in live host).** Added private `pbr_bridge` + `pbr_native_present_tex`, `prepare_pbr_frame_input`, and `render_viewport_frame_zero_copy`. Same-device `eframe` frames render straight into `pbr_bridge` (`ZeroCopyGpuOnly`) and paint the registered native `egui::TextureId`. Headless/software/mismatched-device paths keep the exact existing CPU fallback (`existing.set`). |
| 2 | `viewport_3d.rs:2906` | `ViewMode3D::TesseraVisBuf` (`draw_tessera_visbuf_viewport`) | **Yes** — `TesseraVisBufViewState::composite_texture()` (`ZeroCopyViewportBridge`, `Rgba8Unorm`). | **Already zero-copy** in live host via `tessera_eframe_host::ensure_native_present_registration` + `render_tessera_visbuf_frame_gpu_only` (`viewport_3d.rs:2855-2897`). Line 2906 runs only when `tessera_egui_wgpu_host` is `None` or on another device. | **Already fixed (no change needed).** |
| 3 | `viewport_3d.rs:2984` | `ViewMode3D::TesseraVisBufGpuDriven` (`draw_tessera_gpu_driven_viewport`) | **Yes** — `TesseraGpuDrivenViewState::composite_texture()` (`tessera_gpu_driven_view.rs:881`) and `render_frame_gpu_only` (`tessera_gpu_driven_view.rs:1451`) already exist. | Unconditionally calls `render_tessera_gpu_driven_frame` → `view.render_frame` → blocking `read_texture_rgba8` (`map_async` + `device.poll`) → `last_frame_rgba` → `ColorImage` → `existing.set` every frame. | **Not modified here (receipt gate in `main.rs`).** See seam notes below. |

## Byte-Cost Math (`Rgba8Unorm`, 4 B/px, 256 B row alignment)

| Resolution | Unpadded row (B) | Padded row (B) | Bytes/frame (CPU copy) | Round-trip @ 60 Hz (1 down + 1 up) | Round-trip @ 120 Hz (1 down + 1 up) | Zero-copy readback/upload |
|------------|------------------|----------------|------------------------|------------------------------------|-------------------------------------|---------------------------|
| `480×300` (default `pbr_viewport_size` cap) | 1,920 | 2,048 | 576,000 B (562.5 KiB) | 65.9 MiB/s | 131.8 MiB/s | **0 B/frame** |
| `864×624` (selected flora cap) | 3,456 | 3,584 | 2,156,544 B (2.06 MiB) / 2,236,416 B staged | 246.8 MiB/s | 493.6 MiB/s | **0 B/frame** |
| `1120×720` (selected person HW cap) | 4,480 | 4,608 | 3,225,600 B (3.08 MiB) / 3,317,760 B staged | 369.1 MiB/s | 738.3 MiB/s | **0 B/frame** |
| `1280×720` (native HD) | 5,120 | 5,120 | **3,686,400 B (3.52 MiB)** | **421.9 MiB/s** | **843.8 MiB/s** | **0 B/frame** |
| `1920×1080` (native FHD) | 7,680 | 7,680 | **8,294,400 B (7.91 MiB)** | **949.2 MiB/s** | **1,898.4 MiB/s** | **0 B/frame** |

*Note:* The `LitPbrAgx` path also previously performed an extra CPU `memcpy` (`output.rgba8` → `self.rgba_scratch` → `ColorImage`) before `egui_wgpu::Renderer::update_texture` re-uploaded the texture to the GPU. On a same-device `eframe` host, `render_viewport_frame_zero_copy` replaces that entire round-trip with a single GPU-local `copy_texture_to_texture` (`u_ldr` → `pbr_bridge`, same `Rgba8Unorm` format, zero staging buffers, zero `map_async`, zero `device.poll`).

## Why Site 3 (`TesseraVisBufGpuDriven`) Was Deferred (Exact Seam)

`TesseraGpuDrivenViewState` already has both `composite_texture()` and `render_frame_gpu_only()`.
Wiring it in `draw_tessera_gpu_driven_viewport` is blocked solely on coordinated updates outside
`viewport_3d.rs`:

1. `crates/foreplay-editor/src/main.rs:650` and `1022`: the frozen Wave J/L window-capture gate
   checks `snapshot.gpu_driven_tex_set` (`state.tessera_gpu_driven_view_tex.is_some()`).
2. `crates/foreplay-editor/src/main.rs:666`, `674`, and `776`: the receipt JSON explicitly
   hardcodes that `TesseraVisBufGpuDriven` uses the CPU presentation copy and is **not**
   zero-copy (`g3o_actual_eframe_window_zero_copy_verified` = false).
3. `crates/foreplay-editor/src/tessera_eframe_host.rs`: can gain a sibling
   `ensure_gpu_driven_native_present_registration` (mirroring `ensure_native_present_registration`
   at line 138) alongside dedicated `tessera_gpu_driven_native_present_tex` / `_stale` fields on
   `Viewport3dResidentState` so view rebuilds cleanly `free_texture` the old binding.

Dirty-skipping CPU uploads in `TesseraVisBuf` / `TesseraVisBufGpuDriven` headless mode was
intentionally avoided because existing unit tests (`viewport_3d.rs:3540-3545`, `3748-3752`) assert
`frames >= 4` and `presentation == frames` across 4 identical-camera frames.

## Verification Notes & Risks

- **No `cargo` run by M1** (deferred to Orchestrator batched build).
- **Color-space sanity check on live window:** `ZeroCopyViewportBridge` uses `Rgba8Unorm` view
  matching `tessera_eframe_host.rs:171-183` (same `egui_wgpu::Renderer::register_native_texture`
  convention as `TesseraVisBuf`). Visually spot-check `LitPbrAgx` brightness/contrast once in a
  live `eframe` window.
- **Suggested Orchestrator verification commands:**
  - `cargo test -p foreplay-editor --lib tabs::viewport_3d::tests::unified_scene_renderer_viewport_tiers_and_steady_state_reuse`
  - `cargo test -p foreplay-editor --lib tabs::viewport_3d::tests::tessera_visbuf_view_mode_renders_persistent_editor_view_frame`
  - `cargo test -p foreplay-editor --lib tessera_eframe_host::tests`
  - `cargo check -p foreplay-editor --all-targets`
