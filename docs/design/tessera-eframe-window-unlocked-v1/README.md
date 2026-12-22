# Tessera eframe window — Wave I G3o unlocked retry: real presented window frame captured (same-device zero-copy) + GPU-driven 1M window capture

**Date:** 2026-12-22 (unlocked retry, 06:53–07:23 CST)
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave I **G3o Actual eframe window capture** — previously
[BLOCKED by the locked macOS console](../tessera-eframe-window-v1/README.md)
**Authority:** [closure board](../continuum-tessera-closure-board.md) Wave I G3o · Wave F
[Tessera eframe host](../tessera-eframe-host-v1/README.md) §4 · Wave E
[Gate T](../tessera-gate-t-v1/README.md) · GPU-driven:
[Wave J G3s](../tessera-gpu-driven-mainview-v1/README.md) /
[Wave L G3w persistent 1M scene](../tessera-gpu-driven-mainview-1m-scene-v1/README.md)
**Evidence:** [receipt.json](receipt.json) (gate sphere, authoritative) ·
[manifest.json](manifest.json) · [run.log](run.log) ·
[eframe_window_screenshot.png](eframe_window_screenshot.png) ·
[screen_lock_probe.txt](screen_lock_probe.txt) · tests `tests-*.log`
**GPU-driven 1M evidence:** [gpu-driven-1m/receipt.json](gpu-driven-1m/receipt.json) ·
[gpu-driven-1m/eframe_window_screenshot.png](gpu-driven-1m/eframe_window_screenshot.png) ·
[gpu-driven-1m/run.log](gpu-driven-1m/run.log)

## STATUS: CAPTURED — an actual presented eframe window frame was captured

The real `foreplay-editor --gui` eframe window opened, acquired its wgpu surface successfully, ran
the same-device zero-copy TesseraVisBuf present path and delivered
`egui::Event::Screenshot`; the probe saved a 2880×1732 PNG of the presented window and exited 0.
The previously blocked [tessera-eframe-window-v1 receipt](../tessera-eframe-window-v1/receipt.json)
is untouched.

| gate flag | value | basis |
|---|---|---|
| `g3o_actual_eframe_window_zero_copy_verified` | **true** | real window: same-device host installed (`Existing`, instance/adapter/device/queue same), native texture registered once, zero-copy frames 3 at screenshot request, 1 CPU readback only, screenshot delivered |
| `g3o_window_screenshot_captured` | **true** | `ViewportCommand::Screenshot` → `Event::Screenshot` → [eframe_window_screenshot.png](eframe_window_screenshot.png), 2880×1732, 2,658,650 B, 4,988,160 lit pixels |
| `g3o_actual_eframe_window_opened` | **true** | winit window `Foreplay Sandbox`, inner 2880×1732 px @2×, visible |
| `g3o_same_device_host_installed_in_window` | **true** | host + window use the editor's Metal device (`Apple M5`, IntegratedGpu) |
| `g3o_actual_eframe_window_gpu_driven_screenshot_captured` | **true** | (GPU-driven 1M receipt) real window screenshot via `ViewMode3D::TesseraVisBufGpuDriven` |
| `g3o_gpu_driven_1m_window_captured` | **true** | (GPU-driven 1M receipt) 1,006,560-triangle persistent sphere, 1 build, 3 frames, 3 readbacks |
| `t01_closed` | **false** | unchanged; no DAG/streaming/timing closure claim |

## 1. Headline: gate sphere, same-device zero-copy TesseraVisBuf window present

[receipt.json](receipt.json) `status = "captured"`, exit code 0, 6,631.9 ms.

| measured | value |
|---|---|
| window | `Foreplay Sandbox`, inner 2880×1732 px, outer 2880×1796 px, scale 2.0, monitor 3024×1964 @2 |
| adapter | Apple M5 / Metal / IntegratedGpu, window surface target `Bgra8Unorm` |
| handoff | `WgpuSetup::Existing`; instance_same / adapter_same / device_same / queue_same = true; host_install_ok=true |
| egui UI passes in the window | 6 |
| screenshot requested | UI pass 4 at 1,909.8 ms, `zero_copy_present_frames=3`, `presentation_readbacks=1`, view 512×300 |
| screenshot received | UI pass 6 at 3,365.3 ms (`Event::Screenshot`) |
| Tessera view | builds 1, frames rendered 4, CPU presentation readbacks 1, **zero-copy present frames 3**, registrations 1, stale releases 0, `native_present_error=null` |
| scene counts | 7 draw items / 7 instances, 240 triangles, 8 clusters, 648 cluster vertices, 648 source vertices |
| dispatch | clear `[2400,1,1]`, raster `[8,1,1]`, finalize `[1,1,1]`, shade `[64,38,1]`, composite 3 verts × 1 instance, `hw_fallback_indirect=true` |
| last submit | 3.54 ms (app-side submit; not a timing claim) |
| validation | `validation_render_error=null`; `validation_render_scopes=0` recorded by the view |
| surface status | `acquire_occluded_calls=2`, `acquire_other_status_calls=0`, last non-success `Occluded` (two early frames only; then at least one successful acquire + present, proven by the delivered screenshot) |
| screenshot | PNG 2880×1732, 2,658,650 B, 4,988,160 lit pixels (`rgb>24`), non-black = all pixels, 42,141 distinct RGB colours, mean RGB (153.86, 163.00, 181.66) |

Visual check of the PNG: it is the actual editor window — title bar/workspace, the Outliner listing
the added `TesseraWindowCaptureSphere`, the 3D viewport with the lit blue Polyamour sphere, and the
bottom status bar reading **`Tessera-VisBuf` · WgpuRayQuery**. SHA-256
`fdc242da2d1ddbd12020188ba0970ceb65c8797addcbe8804f6ca3ff48cd79dd`.

## 2. GPU-driven 1M persistent sphere (`ViewMode3D::TesseraVisBufGpuDriven`)

[gpu-driven-1m/receipt.json](gpu-driven-1m/receipt.json) `status = "captured"`, exit 0, 42,837.3 ms
(the first UI frame takes 35.5 s because it builds the 1M mesh + cluster DAG + GPU view).

| measured | value |
|---|---|
| view mode | `ViewMode3D::TesseraVisBufGpuDriven` (512×300) |
| scene | empty active `IrScene` + one persistent `MeshInstance3D` node via `EditorCommand::InsertNode`: `polyamour_primitive=tessera_displaced_sphere`, `stacks=700`, `slices=720`, `radius=5.0` (parameters only, no mesh arrays) |
| source triangles / vertices | **1,006,560** / 505,421, 1 draw item, 1 instance |
| cluster DAG | 20,997 clusters, 4 LOD levels `[7923, 4648, 4285, 4141]`, 16,856 edges, 4,141 roots, 7,923 leaves, DAG triangles per LOD `[1006560, 585740, 539132, 520648]` |
| builds / frames / readbacks | 1 build, 3 frames rendered, 3 CPU presentation readbacks, draw_only_frames 0, texture handle set, error null |
| dispatch | raster `[20997,1,1]` indirect (`raster_indirect=true`), clear `[2400,1,1]`, finalize `[1,1,1]`, shade `[64,38,1]`, composite 3×1, `hw_fallback_indirect=true`, `hw_render_pass_indirect=false` |
| screenshot requested / received | pass 3 at 37,325.6 ms (frames=3) → pass 5 at 40,019.2 ms |
| surface status | 2 Occluded, 0 other (early frames only) |
| screenshot | PNG 2880×1732, 2,431,555 B, 4,988,160 lit pixels, 17,086 distinct colours, mean RGB (177.35, 167.66, 164.73) |

Visual check: the PNG shows the editor window with the single `Tessera1MDis…` node, the displaced
sphere, and the bottom status bar reading **`Tessera-VisBuf-GPU-driven` · WgpuRayQuery**. SHA-256
`b0653f18923159b62e799ba8d7eec762ed2e46f9991cabed7fe088d82699a57e`.

**Honest scope of the GPU-driven run:** `ViewMode3D::TesseraVisBufGpuDriven` presents through the
editor's **CPU presentation copy** (`ZeroCopyViewportBridge` texture → `ColorImage` →
egui `TextureHandle`), NOT the same-device zero-copy bridge. Its receipt therefore has
`g3o_actual_eframe_window_zero_copy_verified=false`, zero-copy counters 0, and
`tessera_view.available=false`; it only asserts the GPU-driven screenshot capture flags. The
zero-copy claim belongs to the gate-sphere receipt in §1.

## 3. What actually blocked the unlocked retry: the window was behind the frontmost app

The console lock was really gone: `screen_lock_probe.txt` at 06:53 shows
`CGSSessionScreenIsLocked` / `CGSSessionScreenLockedTime` **absent**, `launchctl managername` Aqua,
`CGDisplayIsAsleep=false`, `CGDisplayIsActive=true`.

But the first unlocked retry (existing code, no window activation) timed out exactly like the
locked run: 641 UI passes, **640/640 surface acquires `Occluded`**, no screenshot. The window was
created (`is_visible=true`, 2880×1732) but sat behind the frontmost full-screen app, so wgpu's
surface acquire returned `Occluded` and egui-wgpu's default `SurfaceErrorAction::SkipFrame`
skipped every paint.

Diagnostic proof: launching the same process and calling AppKit
`NSRunningApplication.activateWithOptions(NSApplicationActivateAllWindows)` ~4 s in flipped
`viewport_visible=true / occluded=false` and the full run captured a 2880×1732 PNG (zero_copy=3)
and exited 0. So the remaining blocker was window occlusion, not the lock nor the Tessera path.

**Fix (env-gated to the capture probe only):** capture launches set
`native_options.viewport = …with_always_on_top()` and send one `ViewportCommand::Focus` on the
first UI pass. With that, the exact documented command below succeeds standalone (no external
activation helper): the final runs had only 2 early `Occluded` acquires, then captured and exit 0.

## 4. Code changes (minimal additive; capture env-gated; no renderer/Tessera core change)

All in [crates/foreplay-editor/src/main.rs](../../../crates/foreplay-editor/src/main.rs):

| what | where |
|---|---|
| `WindowCaptureScene` {`GateSphere`, `Tessera1m`} + `parse_window_capture_scene`; `WindowCaptureConfig.scene` from `FOREPLAY_WINDOW_CAPTURE_SCENE` (`gate-sphere` default, `tessera-1m`) | L178, L186, L232 |
| `FOREPLAY_VIEW_MODE_3D` is no longer overwritten inside capture mode; default view mode per scene (gate → `TesseraVisBuf`, 1M → `TesseraVisBufGpuDriven`) | run_native setup |
| capture window `with_always_on_top()` + one `ViewportCommand::Focus` on UI pass 1 | L1665, L975 |
| snapshot reads the GPU-driven view (builds, frames, readbacks, draw_only, scene counts, dispatch counts, errors, width/height) | `snapshot_window_host_state` |
| GPU-driven capture trigger: `gpu_driven_view_builds>0 && texture_handle_set && gpu_driven_frames_rendered >= FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES` | L1019–1035 |
| receipt gains `gpu_driven_view` section + `g3o_actual_eframe_window_gpu_driven_*` / `g3o_gpu_driven_1m_*` flags; `g3o_actual_eframe_window_zero_copy_verified` is forced false in GPU-driven mode; honest captured-vs-timeout limitations | base_receipt |
| 1M scene: clear active scene to `IrScene::new("Tessera 1M Window Capture")` then insert `tessera_gpu_driven_1m_scene_node` via `EditorCommand::InsertNode`, camera yaw π/2 / pitch 0 / distance 58.041 / fov 15° (Wave L G3w proof camera) | L458–521 |
| parse unit test for the new scene names | L2109 |

Why the 1M scene is cleared: the GPU-driven hierarchical culler traverses ONE shared
`ClusteredMesh` per view. With the starter scene's several meshes the first GPU-driven attempt
failed with `draw item 6 has different geometry than draw item 0; … multi-mesh hierarchy traversal
is not implemented` (0 builds, timeout). Starting from an empty active scene (like
`ForeplayEditorApp::new` in the G3w 1M example) and adding only the 1M node gives draw_items=1 and
the captured frame above. This is a documented limitation of the existing GPU-driven path, not
addressed here.

## 5. Verified / not verified

**Verified now**

- A real eframe window acquired its surface after the window was brought frontmost, produced a
  presented frame, and eframe's own in-window screenshot (`ViewportCommand::Screenshot` →
  egui-wgpu readback of the rendered window surface → `Event::Screenshot`) delivered pixels.
- Same-device host (`Existing` wgpu handoff, identical instance/adapter/device/queue) + native
  texture registration: `zero_copy_present_frames=3` at request, one CPU presentation readback,
  screenshot captured — the gate-sphere zero-copy window flag is now true.
- The persistent 1M-triangle displaced-sphere node goes through the production editor UI's
  GPU-driven view (cluster DAG build, indirect raster, GPU-produced visbuf work items) in the
  real window, and a window screenshot of it was captured (CPU presentation path).

**Not verified / limits**

- GPU-driven presentation is **not** zero-copy (see §2); `ViewMode3D::TesseraVisBufGpuDriven`
  still uses `ColorImage` → egui `TextureHandle`.
- No interactive input (click/drag/menu/focus) was exercised; the window was launched from a
  background terminal session and closed itself after the capture.
- Counters are per editor UI pass / frame submission, not a timing measurement. Frame timing,
  T-01 closure (streaming, culling parity, 60 Hz) remains out of scope → `t01_closed=false`.
- `validation_render_scopes=0` in these receipts (the view records no scope count on this path);
  `validation_render_error=null` only means no error was recorded.
- The closure board row 243 was not edited by this slice; it still describes the locked blocker.
- On this unlocked retry the OS-level `screencapture` was not used for evidence (the screenshot is
  eframe's in-window readback). `os_screen_recording_used=false`.

## 6. Exact commands (isolated target `CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-retry2-target`)

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine

CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-retry2-target \
  cargo build -p foreplay-editor --bin foreplay-editor

OUT=$PWD/docs/design/tessera-eframe-window-unlocked-v1
FOREPLAY_VIEW_MODE_3D=tessera-visbuf \
FOREPLAY_WINDOW_CAPTURE_DIR=$OUT \
FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES=3 \
FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS=45000 \
FOREPLAY_WINDOW_CAPTURE_VERBOSE=1 \
  /tmp/foreplay-tessera-window-retry2-target/debug/foreplay-editor --gui      # exit 0, receipt captured

FOREPLAY_VIEW_MODE_3D=tessera-gpu-driven \
FOREPLAY_WINDOW_CAPTURE_SCENE=tessera-1m \
FOREPLAY_WINDOW_CAPTURE_DIR=$OUT/gpu-driven-1m \
FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES=3 \
FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS=120000 \
FOREPLAY_WINDOW_CAPTURE_VERBOSE=1 \
  /tmp/foreplay-tessera-window-retry2-target/debug/foreplay-editor --gui      # exit 0, receipt captured

CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-retry2-target \
  cargo test -p foreplay-editor --bin foreplay-editor tessera_window_view_mode_tests -- --nocapture
# 2 passed (parse_view_mode_3d + parse_window_capture_scene)

CARGO_TARGET_DIR=/tmp/foreplay-tessera-window-retry2-target \
  cargo test -p foreplay-editor --lib tessera_eframe_host -- --nocapture
# 1 passed (builds=1 frames=4 presentation_readbacks=1 zero_copy_present_frames=3 registrations=1)
```

`FOREPLAY_WINDOW_CAPTURE_DIR` behaviour for the gate sphere is the same one-shot probe as the
blocked receipt: add the deterministic scene, wait for N zero-copy frames, request screenshot,
save PNG + `receipt.json`, close. `FOREPLAY_WINDOW_CAPTURE_SCENE=tessera-1m` selects the persistent
1M sphere scene; `FOREPLAY_VIEW_MODE_3D` can be any existing view mode string.

## 7. Attempt log (honest, including the failed unlocked attempts)

| time | what | result |
|---|---|---|
| 06:53 | lock probe | unlocked: `CGSSessionScreenIsLocked` absent, Aqua, display awake/active |
| 07:02–07:03 | unlocked retry, existing hooks (no always-on-top) | timeout 46.1 s, 641 UI passes, **640 Occluded**; window behind frontmost app |
| 07:03 | diagnostic: launch + AppKit `NSRunningApplication.activateWithOptions(…)` | **captured** 2880×1732 PNG, zero_copy=3, exit 0 (exact same hooks, activation only) |
| 07:09 | + capture-window `with_always_on_top()` + `ViewportCommand::Focus` | **captured** standalone, exit 0, 6.6 s |
| 07:10–07:12 | GPU-driven 1M first try (starter scene + 1M node) | timeout 120.2 s: `draw item 6 has different geometry than draw item 0` → 0 builds |
| 07:12–07:16 | clear active scene for the 1M capture scene (one shared ClusteredMesh) | **captured**, exit 0 (86.0 s) |
| 07:16–07:19 | final text/log fixes + both captures re-run | gate captured 6,631.9 ms; GPU-driven 1M captured 42,837.3 ms; both exit 0 |
| 07:21–07:22 | unit tests | 2 parser tests passed; headless host test passed |

## 8. Files in this slice

| file | note |
|---|---|
| `README.md` | this report |
| `receipt.json` | gate sphere, `status=captured`, gate flags true |
| `eframe_window_screenshot.png` | gate sphere window screenshot (2880×1732) |
| `run.log` | gate sphere run stdout/stderr |
| `screen_lock_probe.txt` | unlocked console / display probe |
| `tests-window-view-mode-parse.log` | 2 passed |
| `tests-tessera-eframe-host-headless.log` | 1 passed |
| `gpu-driven-1m/receipt.json` | GPU-driven 1M, `status=captured` |
| `gpu-driven-1m/eframe_window_screenshot.png` | GPU-driven 1M window screenshot (2880×1732) |
| `gpu-driven-1m/run.log` | GPU-driven 1M run stdout/stderr |
| `manifest.json` | sha256/bytes inventory for all of the above + commands + gate flags |

Old blocked receipt in [`../tessera-eframe-window-v1/`](../tessera-eframe-window-v1/README.md) was
not modified.
