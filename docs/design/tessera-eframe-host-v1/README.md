# Tessera eframe host — Wave F G3g: same-device stock host zero-copy present

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave F **G3g Desktop same-device host**
**Authority:** [closure board](../continuum-tessera-closure-board.md) Wave F · [Wave E gate T](../tessera-gate-t-v1/README.md) §3 (the blocker this removes) · [main-view slice](../tessera-main-view-slice-v1/README.md)
**Evidence:** [receipt.json](receipt.json) (authoritative values) · [manifest.json](manifest.json) (sha256/bytes) · [editor_ui_tessera_eframe_host.png](editor_ui_tessera_eframe_host.png) · test logs `tests-*.log`

**Status: the stock eframe/editor host now shares the editor's wgpu device/queue and the Tessera
bridge is registered natively; headless same-device host test + capture measure zero-copy frames.
An actual eframe window has NOT been opened; the window/surface path is unverified.**

| gate flag | value |
|---|---|
| `g3g_same_device_host_wiring_delivered` | **true** — editor → eframe `WgpuSetup::Existing`, `cc.wgpu_render_state` installed |
| `g3g_wgpu_setup_existing_handoff_built` | **true** — setup kind `Existing`; instance/adapter/device/queue handle-identical |
| `g3g_deterministic_same_device_host_test_added` | **true** — `tessera_eframe_host::tests::stock_host_same_device_registration_measures_zero_copy_frames` |
| `g3g_headless_same_device_zero_copy_frames_measured` | **true** — test 3/4 frames, capture 5/6 frames |
| `stock_eframe_cpu_presentation_copy_removed_for_installed_host` | **true** (installed same-device host path; headless evidence) |
| `g3g_actual_eframe_window_zero_copy_verified` | **false** |
| `ta_closed_for_gate_capture_wave_e` | true (unchanged, Wave E gate capture scope) |
| `t01_closed` | **false** (unchanged) |

## 1. The Wave E blocker and the chosen direction

Wave E's gate capture built its `egui_wgpu::Renderer` on the editor's own device, so zero-copy
present worked there. The normal eframe desktop host still got eframe's separately-created device:
`RenderState.device != app.render_device.device()`. wgpu textures cannot be shared across devices
by the safe API, so the editor fell back to `read_texture_rgba8 → ColorImage → TextureHandle` for
every displayed frame.

| approach | verdict |
|---|---|
| eframe creates the device; editor adopts it via `WgpuRenderDevice::from_existing` | **not** the main path: eframe's default `device_descriptor` requests `wgpu::Limits::default()` (max 8192 texture dimension, default storage limits, no optional features) while the editor's `new_or_fallback` requests raised storage/buffer limits and optional features for its PBR/shadow/compute pipelines. Adopting it would lose capabilities. `from_existing` is still added (additive) for hosts that already own a **compatible** wgpu setup. |
| **editor owns the wgpu device; eframe adopts it via `egui_wgpu::WgpuSetup::Existing`** | **chosen** — every editor pipeline keeps the limits/features it was built with, and eframe's egui-wgpu renderer is built on exactly the same wgpu handles. Public, safe API only. |

## 2. Implementation

### 2.1 Editor → eframe device handoff (`crates/foreplay-editor/src/main.rs`)

Before `eframe::run_native`, the editor already owns a `WgpuRenderDevice` (instance, adapter,
device, queue). The entry point now builds:

```rust
if let Some(wgpu_config) = app.render_device.as_ref().and_then(
    foreplay_editor::tessera_eframe_host::existing_device_wgpu_configuration,
) {
    native_options.wgpu_options = wgpu_config;
}
```

`existing_device_wgpu_configuration` returns
`egui_wgpu::WgpuConfiguration { wgpu_setup: WgpuSetup::Existing(WgpuSetupExisting { instance,
adapter, device, queue }), ..Default::default() }` cloned from that `WgpuRenderDevice`. eframe's
`RenderState.instance/adapter/device/queue` are therefore the **same** wgpu handles (no second
device, no second queue, no unsafe/private wgpu access).

Then the `run_native` creator closure installs the render state that eframe built:

```rust
if let Some(render_state) = cc.wgpu_render_state.as_ref() {
    app.install_tessera_egui_wgpu_host(render_state)?; // checked: same instance + device
}
```

`ForeplayEditorApp` gained `pub tessera_egui_wgpu_host: Option<eframe::egui_wgpu::RenderState>`.

### 2.2 Native texture registration for the stock host (`tessera_eframe_host.rs`, `viewport_3d.rs`)

`install_tessera_egui_wgpu_host` stores the host render state only when it is on the editor's own
wgpu setup; otherwise install fails, nothing changes, and the labelled CPU presentation copy stays
active. In the viewport draw (`draw_tessera_visbuf_viewport`):

1. `ensure_native_present_registration` runs after the scene sync. Once the persistent
   `TesseraVisBufViewState` exists and no registration is current, it creates a `TextureView` of
   `TesseraVisBufViewState::composite_texture()` and calls
   `egui_wgpu::Renderer::register_native_texture(&host.device, &view, Linear)`, storing the
   returned `egui::TextureId` in `Viewport3dResidentState::tessera_native_present_tex`.
2. While the view is current (`width`/`height`/`scene_digest` match) and a native id is present,
   the draw path calls `render_tessera_visbuf_frame_gpu_only` — `render_and_composite` only: no
   `read_texture_rgba8`, no staging buffer, no `map_async`, no `device.poll`, no
   `ctx.load_texture` — and paints `painter.image(native_id, rect, uv, …)` directly.
3. On the frame that creates a view (frame 0) the existing
   `render_tessera_visbuf_frame` CPU presentation copy still runs once, then the bridge texture
   is registered and that native id is painted. Every following frame is zero-copy. A
   `presentation_readbacks = 1` over N frames is the expected shape.
4. On a rebuild the old `TextureId` is retired (`tessera_native_present_stale`), and the next
   registration calls `egui_wgpu::Renderer::free_texture(&old)` before registering the new view.
   New counters: `tessera_native_present_registrations`, `tessera_native_present_releases`,
   `tessera_native_present_error`.

### 2.3 Same-device guard — what the first test run caught

The first test built a second `WgpuRenderDevice` and asserted that a host `RenderState` with that
device is rejected by `host.device != editor_device`. It was **not** rejected. `wgpu::Device`'s
`PartialEq` compares backend device ids, and wgpu-core device ids are only unique inside one
`wgpu::Instance` (two freshly created instances both number their first device `0`). So the guard
now requires the same `wgpu::Instance` (Arc-address equality in wgpu) **and** the same
`wgpu::Device`; the mismatch test uses a real other-instance renderer. The stock path satisfies
both because eframe was handed the editor's instance and device clones.

### 2.4 Additive `foreplay-render` API

`WgpuRenderDevice::from_existing(instance, adapter, device, queue)` adopts an existing setup: no
new adapter/device/queue is created, `HardwareCapabilities` are derived from
`adapter.get_info()/features()` and the live device's `features()/limits()`, and
`init_hardware_pipelines` builds the standard pipelines on the supplied device. The caller must
supply a device that requested the features/limits those pipelines need (the editor's
`new_or_fallback` device is the canonical one). This is the additive path for hosts that already
own a wgpu setup (the reverse direction from the editor → eframe handoff); the main path above
does not need it.

## 3. Evidence

### 3.1 Deterministic same-device host test

`crates/foreplay-editor/src/tessera_eframe_host.rs` →
`stock_host_same_device_registration_measures_zero_copy_frames` (hardware adapter required; skips
on CPU-only). It builds an `egui_wgpu::Renderer` on the editor's own device/queue, constructs a
public-field `egui_wgpu::RenderState` with that renderer (the same fields eframe fills), installs
it via `install_tessera_egui_wgpu_host`, then runs 4 real editor UI frames with one egui
`Context` (`ctx.run_ui` → `ForeplayEditorApp::render_ui` → production
`ViewMode3D::TesseraVisBuf` draw) and rasterizes the whole UI offscreen with that renderer.
It also asserts a renderer on a different device/instance is rejected without clearing the
working host. Result (Apple M5, Metal, 1280×720):

```
tessera eframe host: builds=1 frames=4 presentation_readbacks=1 zero_copy_present_frames=3 registrations=1
test tessera_eframe_host::tests::stock_host_same_device_registration_measures_zero_copy_frames ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 252 filtered out
```

The final offscreen screenshot has > 10 000 lit pixels, i.e. the native `TextureId` is actually
painted. Log: `tests-tessera_eframe_host.log`.

### 3.2 Headless capture

`cargo run -p foreplay-editor --example tessera_eframe_host_capture -- --out docs/design/tessera-eframe-host-v1`

- Device/queue: Apple M5, Metal, IntegratedGpu; editor device 512×300 visbuf view inside a 1440×900
  editor UI; 6 egui frames; 1 persistent Tessera build.
- Frame history: frame 0 → `frames_rendered=1, presentation_readbacks=1, zero_copy_present_frames=0,
  native_present_tex_set=true`; frame 1 → `…, zero_copy=1`; … frame 5 → `frames_rendered=6,
  presentation_readbacks=1, zero_copy_present_frames=5`.
- `zero_copy.zero_copy_present_frames = 5`, `cpu_presentation_frames = 1`,
  `registrations = 1`, `stale_registrations_released = 0`, `native_present_error = null`.
- Handoff: `setup_kind = "Existing"`, `instance_same = adapter_same = device_same = queue_same =
  true`, `host_install_ok = true`, `host_device_equals_editor_device = true`.
- Tessera view: 1 draw item, 1 instance, 2 clusters, 168 triangles, 504 cluster vertices; dispatch
  clear `[2400,1,1]`, raster `[2,1,1]`, finalize `[1,1,1]`, shade `[64,38,1]`, composite 3
  vertices / 1 instance; compressed geometry 6 684 B vs 26 208 B equivalent (3.92×),
  uncompressed vertex-buffer bytes 0.
- Capture: `editor_ui_tessera_eframe_host.png` is the whole 1440×900 editor UI of the last
  (zero-copy) frame: the `ViewMode3D::TesseraVisBuf` sphere view is visible.
- `capture_host.actual_eframe_window = false`, `desktop_window_screenshot = false`.

### 3.3 Targeted editor tests

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-eframe-target`:

| command | result | log |
|---|---|---|
| `cargo test -p foreplay-editor --lib tessera_eframe_host -- --nocapture` | 1 passed | `tests-tessera_eframe_host.log` |
| `cargo test -p foreplay-editor --lib tessera_view -- --nocapture` | 3 passed | `tests-tessera_view.log` |
| `cargo test -p foreplay-editor --lib tabs::viewport_3d::tests -- --nocapture` | 5 passed | `tests-viewport_3d.log` |
| `cargo check -p foreplay-editor --bin foreplay-editor` | exit 0 — the `src/main.rs` handoff + install closure type-checks | (compile check, no log file) |

Regression re-check: the Wave E gate capture example was re-run after these changes with
`--out /tmp/tessera-gate-t-recheck` (not overwriting the committed Wave E artifacts): 6 frames,
`zero_copy_frames=5`, `cpu_presentation_frames=1`, `ta_closed=true`, `t01_closed=false` — the
manual-registration gate host path still works alongside the new installed-host path.

## 4. What remains for the actual eframe window (not claimed)

The wiring is in `src/main.rs` and was verified structurally (the `WgpuSetup::Existing` object
contains the editor's own instance/adapter/device/queue handles; the headless host installs the
same render state and counts zero-copy frames). What is **not** exercised headlessly:

- eframe's own `RenderState` construction from `WgpuSetup::Existing`, winit window/surface creation
  from the editor's instance, `begin_pass`, GPU surface present, on-screen screenshot.
- The call site `cc.wgpu_render_state` / `install_tessera_egui_wgpu_host` inside the real
  `run_native` closure (it is only type-checked).
- The platform caveat: the editor's `WgpuRenderDevice::new_or_fallback` creates
  `wgpu::Instance::default()` without a display handle. eframe documents that some configurations
  (Wayland with GLES) need an instance created with a display handle; there the `Existing` handoff
  may not yield a surface-compatible instance (the editor instance would need the winit display
  handle before the handoff). Not exercised on this macOS/Metal machine.
- Frame timing / p95 and any T-01 closure (DAG/hierarchical culling, streaming, 1M triangles,
  second backend, etc.). `t01_closed = false` remains.

To check on a desktop: launch the editor window (`cargo run -p foreplay-editor --bin foreplay-editor
-- --gui`), select the 3D viewport view mode `Tessera VisBuf (GPU compressed)`, and expect the
stderr line `Tessera zero-copy present: stock eframe host shares the editor wgpu device` (printed
when `install_tessera_egui_wgpu_host` succeeds); an on-screen screenshot/timing receipt is still
to be produced. If the guard rejects the host, the stderr message says so and the CPU presentation
copy stays active.

## 5. Files changed in this slice

| file | change |
|---|---|
| `crates/foreplay-render/src/wgpu_backend.rs` | additive `WgpuRenderDevice::from_existing(instance, adapter, device, queue)` |
| `crates/foreplay-editor/src/tessera_eframe_host.rs` | **new**: `existing_device_wgpu_configuration`, `install_tessera_egui_wgpu_host`, `ensure_native_present_registration`, same-device host test |
| `crates/foreplay-editor/src/lib.rs` | `pub mod tessera_eframe_host`; `tessera_egui_wgpu_host: Option<egui_wgpu::RenderState>` field |
| `crates/foreplay-editor/src/main.rs` | `NativeOptions.wgpu_options = WgpuSetup::Existing(editor device/queue)`; install `cc.wgpu_render_state` in the creator closure |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | auto-register native bridge texture for the installed host, current-view check before the native path, retire/free stale native ids on rebuild, new counters |
| `crates/foreplay-editor/examples/tessera_eframe_host_capture.rs` | **new** headless same-device host capture → `receipt.json`, `manifest.json`, `editor_ui_tessera_eframe_host.png` |
| `docs/design/tessera-eframe-host-v1/**` | this README, receipt, manifest, capture, test logs |
| `docs/design/tessera-gate-t-v1/README.md` | appended Wave F G3g follow-up note (historical Wave E record kept; receipt.json unchanged) |

No Continuum/Tessera DAG files were edited.

## 6. Commands

```sh
export CARGO_TARGET_DIR=/tmp/foreplay-tessera-eframe-target

cargo test -p foreplay-editor --lib tessera_eframe_host -- --nocapture
cargo test -p foreplay-editor --lib tessera_view -- --nocapture
cargo test -p foreplay-editor --lib tabs::viewport_3d::tests -- --nocapture

cargo run -p foreplay-editor --example tessera_eframe_host_capture -- \
  --out docs/design/tessera-eframe-host-v1

# evidence in one line
# Apple M5 (Metal, IntegratedGpu); 1440x900 editor UI / 512x300 visbuf; 6 egui frames; builds 1;
# frames 6; presentation_readbacks 1; zero_copy_present_frames 5; registrations 1;
# handoff Existing: instance_same=true adapter_same=true device_same=true queue_same=true.
```
