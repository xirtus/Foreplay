# Tessera eframe window — Wave I G3o: real editor window launch, same-device host verified, presented-frame capture blocked by the locked console screen

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave I **G3o Actual eframe window capture**
**Authority:** [closure board](../continuum-tessera-closure-board.md) Wave I G3o · Wave F [Tessera eframe host](../tessera-eframe-host-v1/README.md) §4 · Wave E [Gate T](../tessera-gate-t-v1/README.md)
**Evidence:** [receipt.json](receipt.json) (authoritative values) · [manifest.json](manifest.json) (sha256/bytes) · [run.log](run.log) · [screen_lock_probe.txt](screen_lock_probe.txt) · [minimal_eframe_probe_excerpt.log](minimal_eframe_probe_excerpt.log) · [os_screencapture_during_locked_session.png](os_screencapture_during_locked_session.png) · test logs `tests-*.log`

**STATUS: BLOCKED (environment). The real eframe editor window was opened and took the same-device,
zero-copy TesseraVisBuf UI path, but no frame was presented: the macOS console screen was locked,
so `wgpu::Surface::get_current_texture()` returned `CurrentSurfaceTexture::Occluded` on every
attempt and egui-wgpu skipped the paint/present. No actual presented frame was captured.**

| gate flag | value | basis |
|---|---|---|
| `g3o_actual_eframe_window_opened` | **true** | real `foreplay-editor --gui` window via `eframe::run_native`: winit reports `Foreplay Sandbox`, inner 2880×1732 px @2×, `is_visible=true` |
| `g3o_same_device_host_installed_in_window` | **true** | `WgpuSetup::Existing` accepted by eframe; in the window `host.instance == editor.instance`, `adapter/device/queue` identical; host install ok |
| `g3o_window_screenshot_captured` | **false** | `ViewportCommand::Screenshot` sent at ui pass 4; `Event::Screenshot` never arrived in 480 passes / 20 s |
| `g3o_actual_eframe_window_zero_copy_verified` | **false** | no surface acquire succeeded → no `begin_pass`, no `queue.present`; `Event::Screenshot` never delivered |
| `g3g_actual_eframe_window_zero_copy_verified` | **false** (unchanged) | Wave F receipt kept unchanged; G3o did not produce the on-screen proof |
| `t01_closed` | **false** | unchanged |

## 1. What was tried — env/CLI hooks in `main.rs` (scope: editor main/example + docs)

`crates/foreplay-editor/src/main.rs` gained three opt-in hooks; none changes a normal `--gui` launch:

| hook | meaning |
|---|---|
| `FOREPLAY_VIEW_MODE_3D` | selects the 3D viewport view mode the GUI opens in (`tessera-visbuf`, `lit-pbr-agx`, …). Used for just showing the Tessera view interactively. |
| `FOREPLAY_WINDOW_CAPTURE_DIR=<dir>` | enables a one-shot **real-window probe**. Before `run_native` a deterministic gate-style scene (one `MeshInstance3D` + `polyamour_primitive=Sphere`, camera yaw −0.62 / pitch 0.30 / distance 3.5 / fov 52°, `ViewMode3D::TesseraVisBuf`) is added. A `WindowProbeApp` wraps `ForeplayEditorApp` inside the real eframe window, counts the real window's Tessera counters per UI pass, sends `egui::ViewportCommand::Screenshot(UserData::default())` once `zero_copy_present_frames ≥ N`, then on `egui::Event::Screenshot` saves the PNG + `receipt.json` and closes the window. |
| `FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES` (default 3), `..._TIMEOUT_MS` (default 60000), `..._HOLD_MS` (default 0), `..._VERBOSE` (1 = per-frame counters) | probe knobs. On timeout the probe writes the receipt and exits non-zero. |

The same edit wraps `WgpuConfiguration.on_surface_status` (delegating to egui-wgpu's default
decision) to tally **non-success surface acquires** — this is what produced the direct
`Occluded` evidence below. `crates/foreplay-editor/examples/eframe_screenshot_probe.rs` is a
minimal default eframe 0.36.2 wgpu app (no Foreplay state) that logs eframe/egui-wgpu and requests
one screenshot after 3 UI frames. `log = "0.4"` was added as a dev-dependency for its logger.

The probe is the production `ForeplayEditorApp` inside the real `eframe::run_native` window; it
only adds the env-selected scene and the screenshot-request wrapper. No core renderer, no
Tessera/wgpu-backend code was changed.

## 2. Measured in the real window — [receipt.json](receipt.json)

```
status                                   "timeout"
elapsed_ms                               20035.66
window.title                             "Foreplay Sandbox"
window.inner_size_px                     [2880, 1732]     (1440×866 logical @ scale 2)
window.outer_size_px                     [2880, 1796]
window.scale_factor                      2.0
window.is_visible                        true
window.monitor                           "Monitor #41057" 3024×1964 @2
adapter                                  Apple M5 / Metal / IntegratedGpu
window_surface_target_format             Bgra8Unorm        (capturable format per egui-wgpu)
tessera view                             512×300 (64-aligned)
handoff.setup_kind                       "Existing"
handoff.instance_same / adapter_same     true / true
handoff.device_same / queue_same         true / true
handoff.host_install_ok                  true
egui ui passes in the real window        480
tessera_renderer_builds                  1
tessera_frames_rendered                  480
presentation_readbacks (CPU copy)        1
zero_copy_present_frames                 479
native_present_tex_set                   true
registrations                            1
stale_registrations_released             0
native_present_error                     null
validation_render_error                  null
screenshot requested at ui pass          4  (zero_copy=3), 842.07 ms
screenshot received                      null
surface acquire: Occluded calls          479
surface acquire: other non-success calls 0
surface acquire: last status             "Occluded"
```

Frame start (first 4 UI passes):

| ui pass | elapsed | tessera builds | frames rendered | presentation_readbacks | zero_copy_present_frames | native tex |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 666.3 ms | 1 | 1 | 1 | 0 | true |
| 2 | 754.6 ms | 1 | 2 | 1 | 1 | true |
| 3 | 837.2 ms | 1 | 3 | 1 | 2 | true |
| 4 | 842.1 ms | 1 | 4 | 1 | 3 | true → screenshot requested |

So in the **real window**, the Wave F design behaved as expected at the app level: first UI pass
creates the persistent view + one CPU copy + one native texture registration; the next 479 UI
passes call `render_tessera_visbuf_frame_gpu_only` (no `read_texture_rgba8`/staging) and paint the
egui-wgpu native `TextureId` — while `presentation_readbacks` stays at 1.

**What that does *not* mean:** after each of those 479 UI passes, eframe tries to acquire the
window surface and wgpu returns `CurrentSurfaceTexture::Occluded` (the `on_surface_status` tally:
479 Occluded, 0 other). egui-wgpu's default action for `Occluded` is `SurfaceErrorAction::SkipFrame`
(`egui-wgpu-0.36.2/src/lib.rs`, WgpuConfiguration default `on_surface_status`), so
`paint_and_update_textures` returns before `begin_render_pass`/`queue.present`/capture. The
zero-copy counter therefore counts the app-side bridge-texture path (render_and_composite +
`painter.image(native_id)` in the egui UI pass) in **a real eframe window**, not a verified
on-surface presentation. `g3o_actual_eframe_window_zero_copy_verified` stays false.

Frame history in `receipt.json` is capped to the first 128 UI passes (to keep the receipt small);
the top-level `zero_copy` / `capture_host` counters are the final values at timeout.

## 3. Exact blocker evidence

1. **Console session is locked.** `CGSessionCopyCurrentDictionary` (Swift, read-only):
   `CGSSessionScreenIsLocked = 1`, `kCGSessionOnConsoleKey = 1`, user `xmacbookm5`.
   `launchctl managername` = `Aqua`. Full text: [screen_lock_probe.txt](screen_lock_probe.txt).
2. **OS screen capture is all black.** `screencapture -x` exited 0 and wrote a 3024×1964 PNG,
   111 971 bytes; decoding it (`sips -s format bmp`) gives **max channel byte 0 and 0 non-black
   pixels out of 5 939 136** → [os_screencapture_during_locked_session.png](os_screencapture_during_locked_session.png).
   No screen-recording permission was changed.
3. **In-window wgpu surface acquire returns Occluded every time** — 479 of 479 (receipt
   `capture_host.surface_status`), `last_non_success_status = "Occluded"`. The run log has the
   first occurrence: `eframe surface acquire non-success status: Occluded (egui-wgpu default handling
   uses its SurfaceErrorAction)` ([run.log](run.log) line 5).
4. **eframe's own window screenshot never arrives, because nothing is painted.** The probe sent
   `ViewportCommand::Screenshot` at ui pass 4 after 3 zero-copy UI passes; `Event::Screenshot` was
   never received through 480 passes / 20 s, then the probe timed out and exited 1
   (`... TIMEOUT after 20.0s (ui_passes=480, zero_copy=479, view_available=true)`).
5. **Not specific to the same-device host / Foreplay state.** A minimal default eframe 0.36.2
   wgpu app ([`examples/eframe_screenshot_probe.rs`](../../../crates/foreplay-editor/examples/eframe_screenshot_probe.rs))
   requesting one screenshot at ui frame 3 logged `Skipping frame due to occlusion.` **6 711 times**
   in a 6 s run (log excerpt) and received **0** `Event::Screenshot` lines, even after extra
   `device.poll(PollType::wait_indefinitely())` calls. See
   [minimal_eframe_probe_excerpt.log](minimal_eframe_probe_excerpt.log).
6. Upstream note: egui-wgpu 0.38.1's changelog lists "Fix wgpu screenshots of hidden windows never
   arriving" (#9285): wgpu only runs the readback callback when something polls; a hidden window
   may never submit the next frame. In our case the frame never even reaches capture — the surface
   acquire itself returns `Occluded` and egui-wgpu skips the frame — so the readback-waiter change
   would not remove this blocker.

## 4. Verdict — what is and is not verified

**Verified (real eframe window path):**

- `eframe::run_native` created the actual window (winit: title, 2880×1732 inner px, visible,
  monitor present) from `src/main.rs`.
- The Wave F `WgpuSetup::Existing` handoff was accepted by eframe in that window: `.instance`,
  `.adapter`, `.device`, `.queue` are identical to the editor's; `install_tessera_egui_wgpu_host`
  succeeded (stderr: `Tessera zero-copy present: stock eframe host shares the editor wgpu device`).
- The real window's UI passes reached production `ViewMode3D::TesseraVisBuf`: 1 build, 1 CPU
  presentation copy, native texture registered once, 479 gpu-only zero-copy UI passes, no error,
  no stale registration, validation scope clean.
- The surface-acquire outcome is observed directly: `Occluded` 479/479 → egui-wgpu skips the frame.

**NOT verified (remains open for G3o):**

- Successful `get_current_texture`, `begin_pass`, `queue.present`, any on-screen pixels, the
  eframe `ViewportCommand::Screenshot` → `Event::Screenshot` path, so **no "actual presented frame"
  and no real-window zero-copy present evidence**.
- Behaviour when the console is unlocked has not been tested. No user input/interaction (menu,
  drag, focus) was tested.
- `t01_closed` unchanged (DAG culling, streaming, 1M triangles, timing etc. out of scope).

## 5. How to finish G3o once the console screen is unlocked

The probe code is ready; rerun into a fresh directory (do not overwrite this blocked receipt):

```sh
export CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-target
cargo build -p foreplay-editor --bin foreplay-editor

OUT=/tmp/tessera-window-unlocked; mkdir -p "$OUT"
FOREPLAY_VIEW_MODE_3D=tessera-visbuf \
FOREPLAY_WINDOW_CAPTURE_DIR="$OUT" \
FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES=3 \
FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS=20000 \
FOREPLAY_WINDOW_CAPTURE_VERBOSE=1 \
/tmp/foreplay-tessera-window-target/debug/foreplay-editor --gui
```

Expected (not yet observed): after 3 zero-copy UI passes the probe sends
`ViewportCommand::Screenshot`; eframe/egui-wgpu captures the rendered window surface
(`output_frame.texture`, after the egui pass, before `queue.present`) and returns
`egui::Event::Screenshot`; the probe writes `eframe_window_screenshot.png` + `receipt.json`
(`status = "captured"`, `g3o_actual_eframe_window_zero_copy_verified = true`) and exits 0. To
just show the view interactively: `FOREPLAY_VIEW_MODE_3D=tessera-visbuf` with no capture env,
then take a macOS screenshot of the window while it is on screen.

## 6. What was run (isolated target dir `CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-target`)

```sh
cargo check -p foreplay-editor --bin foreplay-editor                 # exit 0
cargo build -p foreplay-editor --bin foreplay-editor                 # exit 0
cargo build -p foreplay-editor --example eframe_screenshot_probe     # exit 0

# the actual window attempt recorded in receipt.json / run.log (30 s wall; exit code 1 = timeout)
FOREPLAY_VIEW_MODE_3D=tessera-visbuf \
FOREPLAY_WINDOW_CAPTURE_DIR=$PWD/docs/design/tessera-eframe-window-v1 \
FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES=3 \
FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS=20000 \
FOREPLAY_WINDOW_CAPTURE_VERBOSE=1 \
/tmp/foreplay-tessera-window-target/debug/foreplay-editor --gui

# minimal default eframe 0.36.2 screenshot probe (6–12 s, killed externally; 0 Event::Screenshot)
/tmp/foreplay-tessera-window-target/debug/examples/eframe_screenshot_probe

# Wave F headless same-device host test re-run (passes, 254 filtered out)
cargo test -p foreplay-editor --lib tessera_eframe_host -- --nocapture
#   tessera eframe host: builds=1 frames=4 presentation_readbacks=1 zero_copy_present_frames=3 registrations=1
#   test ...stock_host_same_device_registration_measures_zero_copy_frames ... ok

# new env-hook parser unit test in the main binary (passes)
cargo test -p foreplay-editor --bin foreplay-editor tessera_window_view_mode_tests -- --nocapture
```

A plain `--gui` launch (no env hooks) was smoke-checked: the window still starts and logs the
same-device host line; it was killed after 9 s with the screen still locked.

## 7. Files changed in this slice

| file | change |
|---|---|
| `crates/foreplay-editor/src/main.rs` | `FOREPLAY_VIEW_MODE_3D` + `FOREPLAY_WINDOW_CAPTURE_*` env hooks; `WindowProbeApp` wrapper inside `run_native` (window screenshot request + receipt, timeout, verbose); `on_surface_status` tally; `parse_view_mode_3d` + unit test; deterministic capture scene. Inert when env unset. |
| `crates/foreplay-editor/examples/eframe_screenshot_probe.rs` | minimal default eframe 0.36.2 wgpu screenshot probe with an eframe/egui-wgpu log filter (diagnostic: reaches the same occlusion skip). |
| `crates/foreplay-editor/Cargo.toml`, `Cargo.lock` | dev-dependency `log = "0.4"` for the probe example. |
| `docs/design/tessera-eframe-window-v1/**` | this README, timeout `receipt.json`, `manifest.json`, `run.log`, `screen_lock_probe.txt`, black OS capture PNG, minimal-probe excerpt, test logs. |

No core renderer / wgpu backend / Tessera render code was modified.
