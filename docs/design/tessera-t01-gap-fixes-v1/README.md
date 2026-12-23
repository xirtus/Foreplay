# Tessera T-01 gap fixes — Wave N G3z (v1)

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave N **G3z** — address the Wave M T-01 audit's PARTIAL items with new evidence.
**Supersedes clause verdicts (not evidence):** [Wave M audit](../tessera-t01-closure-audit-v1/README.md)
**Window addendum (2026-12-22 07:24 CST):** [tessera-eframe-window-unlocked-v1](../tessera-eframe-window-unlocked-v1/README.md)
— the unlocked real eframe window capture now makes **T01-12 PASS** at recorded scope (gate-sphere
same-device zero-copy present; separate GPU-driven 1M window screenshot via CPU presentation copy).
Current counts: **12 PASS / 0 PARTIAL / 0 FAIL / 1 NOT_MEASURED**.

## Verdict

**T-01 is still NOT CLOSED** — the Wave M clause table moved from **7 PASS / 3 PARTIAL /
3 NOT_MEASURED** to **11 PASS / 0 PARTIAL / 2 NOT_MEASURED** in Wave N, and the window addendum
moves **T01-12** to PASS → **12 PASS / 0 PARTIAL / 0 FAIL / 1 NOT_MEASURED**:

| # | Clause | Wave M | Now | New evidence |
|---|---|---|---|---|
| T01-1..2 | real mesh in editor main view; GPU indirect dispatch | PASS | PASS | this run re-draws the persistent 1M node in the real UI in the GPU-driven mode |
| T01-3 | actual API dispatch counts | PARTIAL | **PASS** | corrected: **13** compute dispatches/frame (4 cull + 3 prepare + 6), source formula fixed, fresh receipt reports 13, correction note keeps old receipts frozen |
| T01-4..7, T01-9 | oracle, no steady readback, visible pixels, zero validation errors, 1M source | PASS | PASS | reproduced key values (31,027 px / 3,787 clusters / 1,006,560 tris); validation scopes clean |
| T01-8 | before/after frame receipt | PARTIAL | **PASS** | **same-view real-editor-UI pair** (legacy `LitPbrAgx` then GPU-driven), matched inputs, 16-column centring crop, **IoU 0.999967771**; pixel diff recorded |
| T01-10 | hero asset class | NOT_MEASURED | **PASS** | authored **beech-2.glb** (5,708 tris) via a persistent `MeshInstance3D` node with only `tessera_authored_glb_path`, drawn by the real GPU-driven UI path |
| T01-11 | p95 total frame no worse than current path | PARTIAL | **PASS** | release per-frame view benchmark: GPU-driven presenting p95 **11.810 ms** vs legacy UnifiedSceneRenderer **92.757 ms**; fixed-input frame pixels identical across blocks |
| T01-12 | windowed / presented | NOT_MEASURED | **PASS** (window addendum) | real unlocked eframe window: gate-sphere same-device **zero-copy present** (`zero_copy_present_frames=3`) + 2880×1732 screenshot; separate **GPU-driven 1M** window screenshot via **CPU presentation copy** (`zero_copy_present_frames=0`) |
| T01-13 | second backend | NOT_MEASURED | NOT_MEASURED | Apple M5 / Metal only |

`t01_closed=false` in the receipts: T01-13 (second backend) is still NOT_MEASURED. The scorecard row
must not be flipped. Updated, machine-readable clause table: [`gates.json`](gates.json)
(12 PASS / 0 PARTIAL / 1 NOT_MEASURED).

Authority: [`receipt.json`](receipt.json) (SHA-256
`25a77023c336c6d457ab2a0d9d92a85f0ee8ee50a9db9a1a0cb43c4578b89903`), [`manifest.json`](manifest.json),
read-only verifier [`scripts/verify_tessera_t01_gap_fixes.py`](../../../scripts/verify_tessera_t01_gap_fixes.py).

## 1. Dispatch-count correction (T01-3)

Wave M's per-pass numbers were right but the total omitted **three single-workgroup
`cs_hierarchy_prepare_dispatch` passes** (one after each non-bottom non-empty LOD level).

* [Correction note](dispatch_correction.json): old receipts (hashes pinned unchanged) report 10;
  corrected arithmetic is **4 cull + 3 prepare + produce 1 + clear 1 + indirect raster 1 +
  finalize 1 + indirect HW fallback 1 + shade 1 = 13 compute dispatches/frame** (+ 1 composite
  graphics pass).
* Source fix in [`tessera_gpu_driven_view.rs`](../../../crates/foreplay-editor/src/tessera_gpu_driven_view.rs):
  new `TesseraGpuDrivenViewState::prepare_dispatch_count()` and
  `total_compute_dispatches() = cull_dispatch_count() + prepare_dispatch_count() + 6`.
  The three GPU-driven capture examples now also emit a `prepare` block and a count formula that
  names the prepare passes.
* The fresh receipt's `dispatch` block independently reports `hierarchy_cull_dispatches = 4`,
  `prepare_dispatches = 3`, `total_compute_dispatches_per_frame = 13`.
* **Old Wave M receipts/READMEs were not edited** (their hashes are pinned by the Wave M audit).
  See §6: the historical audit verifier now reports the expected G3w source-hash drift because
  the editor source was fixed; its frozen evidence is unchanged.

## 2. Same-view before/after pair (T01-8)

One release run, one real headless editor UI (`ForeplayEditorApp::render_ui`), one persistent
`IrScene` 1M node inserted with `EditorCommand::InsertNode` before UI frame 0:

| | before | after |
|---|---|---|
| view mode | `ViewMode3D::LitPbrAgx` (real editor default legacy viewport) | `ViewMode3D::TesseraVisBufGpuDriven` |
| path | `draw_pbr_agx_viewport → render_viewport_frame → UnifiedSceneRenderer` | `draw_tessera_gpu_driven_viewport → render_tessera_gpu_driven_frame` |
| rays | **editor default `M1: RT Shadows`** (not the earlier reduced `OffForwardPlus` control) | n/a (GPU-driven path) |
| target | 480×300 | 512×300 padded (editor paints centred 480 columns; `crop_left = 16`) |
| hardware GPU | true | yes (wgpu validation clean) |
| pixels | [before_legacy_ui_view_1m.png](before_legacy_ui_view_1m.png) | [after_gpu_driven_ui_view_1m.png](after_gpu_driven_ui_view_1m.png) (cropped); [padded](after_gpu_driven_ui_view_1m_padded.png) |
| full UI | [editor_ui_before_legacy_1m.png](editor_ui_before_legacy_1m.png) | [editor_ui_after_gpu_driven_1m.png](editor_ui_after_gpu_driven_1m.png) |

Matched: same window/layout, same camera (eye (0,0,58.041), fov 15°, near 0.1, far 1000), same
node (parameters `700 × 720`, radius 5.0), same tick (0, **no tick between the pair**), same
lighting/time. After the editor's own centred crop the coverage comparison is:

| metric | value |
|---|---:|
| legacy mask pixels (pixel ≠ dominant clear colour (108,111,130,255)) | 31,028 |
| GPU mask pixels (depth bits ≠ 0, same crop) | 31,027 |
| both / only-legacy / only-GPU | **31,027 / 1 / 0** |
| **coverage IoU** | **0.9999677710455073** |
| whole-frame pixel diff | 144,000 / 144,000 pixels differ, mean abs channel diff 57.018, max 151 |
| union-mask pixel diff | mean abs channel diff 37.308 |
| diff visualisation | [diff_1m.png](diff_1m.png) |

The shading/clear colours of the two renderers differ, so whole-frame colour equality is not
expected and the honest pixel diff is near total; the geometry/visibility agreement is the
coverage IoU. No depth comparison is claimed for this pair (the legacy live path exposes no depth
readback). The crop and matched inputs are all in `receipt.same_view_before_after`.

## 3. Per-frame view timing benchmark (T01-11)

Release build, one fixed 512×300 camera / time / light set, persistent GPU-driven view. Host
wall-clock `Instant` around each view call; **no GPU timestamps are taken or claimed** (the
adapter's `TIMESTAMP_QUERY` feature is recorded only as a fact). Per-frame arrays are in
[`frame_timings.json`](frame_timings.json) and `receipt.timing`.

| timed call | samples | median | p95 | max |
|---|---:|---:|---:|---:|
| GPU-driven `render_frame_gpu_only` (encode+submit) | 96 | 1.011 ms | 9.299 ms | 35.737 ms |
| GPU-driven `render_frame` (plus CPU presentation readback — what the editor calls) | 48 | 3.401 ms | **11.810 ms** | 50.281 ms |
| legacy `UnifiedSceneRenderer` via `render_legacy_control_frame` (same 512×300, editor default ray tier, blocking capture) | 5 | 50.692 ms | **92.757 ms** | 92.757 ms |

* Deterministic fixed-input check: two separate 48-frame blocks produce the **same verification
  RGBA SHA-256** `e4752ed1…bc989e2`.
* **Comparison:** GPU-driven presenting p95 (11.810 ms) <= legacy p95 (92.757 ms) — ratio ~7.9×.
* The legacy benchmark has one untimed warm-up (756.891 ms) before its 5 timed samples. Caveats:
  host wall only; load averages at start/end are recorded (56.45/38.44/33.39 and
  48.74/38.03/33.39 — noisy shared host); the legacy sample is the editor's
  `UnifiedSceneRenderer` blocking-capture
  control entry at 512×300 with the default ray tier, not the 480×300 live UI with
  `AsyncStagingRing` (the one legacy UI before-frame wall time, 9,303.5 ms including setup, is
  recorded separately). This is a per-view-call benchmark, not a presented on-screen frame and not
  a whole eframe frame. It is enough to revaluate the effect clause from PARTIAL to PASS only
  under those stated boundaries; T01-12 was still NOT_MEASURED in Wave N and is closed separately
  by the window addendum (§9), not by this timing receipt.

## 4. Authored GLB hero path (T01-10)

New editor support: [`tessera_authored_glb.rs`](../../../crates/foreplay-editor/src/tessera_authored_glb.rs)
adds an ordinary `MeshInstance3D` node with **only** the property
`tessera_authored_glb_path`. `viewport_3d::resolve_node_tri_mesh` loads the GLB through the
shipped `foreplay-assets` parser and merges all triangle primitives (world transform baked,
normals inverse-transpose) into the same `TriangulatedMesh` contract; nothing is injected into
`frame_input.draw_items`. Scene signature hashing includes the new path property.

This run removed the 1M node (via `EditorCommand::RemoveNode`) and inserted
`Beech2Authored` via `EditorCommand::InsertNode`, then rendered it with the real GPU-driven UI:

| item | value |
|---|---:|
| authored asset | shipped `crates/foreplay-player/src/bin/rainline/data/beech-2.glb` (832,308 B, SHA-256 `51621ca5…b5e029`) |
| source | 5,708 triangles / 6,837 vertices; 3 merged triangle primitives; materials `beech_bark_lod2`, `beech_leaves_lod2` |
| persistent node `.fscn` | 212 B, path only, no mesh arrays (SHA-256 in receipt) |
| GPU-driven DAG | 345 clusters / 4 LOD; 87 selected clusters; 0 overflow |
| visible | 9,035 / 153,600 px = 5.88 % at 512×300; [hero_beech2_gpu_driven.png](hero_beech2_gpu_driven.png) |
| UI screenshot | [editor_ui_hero_beech2.png](editor_ui_hero_beech2.png) |
| builds | 2 total (1M + hero; forced resync after wiping draw items + tick reused the same digest — no rebuild) |
| validation | clean whole-capture + per-frame wgpu Validation scopes |

Scope: this is a **single static authored GLB merged into one DAG geometry** — not a 1M-class
hero, not a multi-mesh hierarchy, and the viewport draw item still uses one albedo colour
(material boundaries are kept as `material_slots`). It addresses the "no imported/authored asset
at all" gap; do not read it as a full hero-character pipeline.

## 5. What changed in code

| file | change |
|---|---|
| `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` | `prepare_dispatch_count()`; corrected `total_compute_dispatches()`; doc comment records the old formula; test now asserts 4 cull + 3 prepare + 6 |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | viewport test uses the corrected total; authored-GLB node resolver + scene-signature hashing |
| `crates/foreplay-editor/src/tessera_authored_glb.rs` | **new**: GLB property/node builder, merged-mesh loader, unit test (beech-2: 5,708 tris) |
| `crates/foreplay-editor/src/lib.rs` | module declaration |
| `crates/foreplay-editor/examples/tessera_gpu_driven_view{,_1m,_1m_scene}_capture.rs` | count formula includes prepare passes; 1M examples also emit a `prepare` block |
| `crates/foreplay-editor/examples/tessera_t01_gap_fixes_capture.rs` | **new** capture: same-view pair, timing benchmark, hero GLB, dispatch check |
| `scripts/verify_tessera_t01_gap_fixes.py` | **new** read-only verifier (hashes, arithmetic, statuses) |

Core visbuf/nanite code was **not** changed.

## 6. Tests / reproduce

Isolated target: `CARGO_TARGET_DIR=/tmp/foreplay-tessera-t01-gaps-target`.

```sh
cargo build --release -p foreplay-editor --example tessera_t01_gap_fixes_capture
/tmp/foreplay-tessera-t01-gaps-target/release/examples/tessera_t01_gap_fixes_capture \
  --out docs/design/tessera-t01-gap-fixes-v1 --timing-frames 48 --legacy-timing-frames 5 --warmup 16
python3 scripts/verify_tessera_t01_gap_fixes.py
python3 scripts/verify_tessera_t01_closure_audit.py
```

* Tests/results are recorded in manifest `tests`: the new authored-GLB unit test passed (1 passed,
  0 failed; 272 filtered out), the release capture exited 0 with all checks passing, and
  `verify_tessera_t01_gap_fixes.py` exits 0. The `tessera_gpu_driven` library test assertions were
  updated for 4 cull + 3 prepare + 6 but were not re-run in this window; the live capture asserts
  the same corrected total (`dispatch_total_is_13`, plus 4/3 checks).
* The Wave M closure-audit verifier was left byte-identical and re-run; it now reports the expected
  G3w-manifest source-hash drift because the editor source was legitimately fixed in this wave.
  Its historical evidence files/receipts are unchanged and it continues to describe the Wave M
  state (10-dispatch receipt). The new verifier is the authority for the updated verdicts.
* `t01_closed=false` remains in every new receipt; no scorecard row is flipped.

## 7. Files

| file | role |
|---|---|
| `receipt.json` / `receipt.sha256` | authoritative fresh metrics |
| `frame_timings.json` | per-frame timing arrays + deterministic hashes |
| `gates.json` | updated 13-clause verdict table (12 PASS / 0 PARTIAL / 1 NOT_MEASURED) + window addendum pointers |
| `dispatch_correction.json` | 10 → 13 correction note with old/new receipt hashes |
| `before_legacy_ui_view_1m.png` | real UI legacy `LitPbrAgx` viewport 480×300 |
| `after_gpu_driven_ui_view_1m.png` | real UI GPU-driven viewport, centred-cropped 480×300 |
| `after_gpu_driven_ui_view_1m_padded.png` | full 512×300 GPU-driven target |
| `diff_1m.png` | amplified abs-channel diff of the same-view pair |
| `editor_ui_before_legacy_1m.png` / `editor_ui_after_gpu_driven_1m.png` | whole 1440×900 headless editor UI frames |
| `hero_beech2_gpu_driven.png` / `editor_ui_hero_beech2.png` | authored GLB GPU-driven view + UI |
| `tessera_1m_scene.fscn` / `tessera_beech2_scene.fscn` | persistent node assets (parameters / path only) |
| `manifest.json` | file hashes, source changes, tests, commands |

## 8. Limits (Wave N receipts; window addendum in §9)

* **No on-screen presented frame in the Wave N receipts**: headless offscreen `egui_wgpu` UI,
  `desktop_window_screenshot=false` (that evidence is unchanged). The separate window addendum
  receipts (§9) capture a real eframe window.
* **No second backend**: Apple M5 / Metal only (T01-13 remains NOT_MEASURED).
* No GPU frame timing (host wall only), no Hi-Z (still opt-in/off), no streaming/skinning,
  no **zero-copy** present for the GPU-driven view (its window capture presents via CPU copy),
  one shared DAG geometry per view (multi-mesh hierarchy still not implemented).

## 9. Window addendum — T01-12 PASS (2026-12-22 07:24 CST)

Evidence: [tessera-eframe-window-unlocked-v1/README.md](../tessera-eframe-window-unlocked-v1/README.md)
· [gate-sphere receipt](../tessera-eframe-window-unlocked-v1/receipt.json) (sha256 `a2819ac4…`)
· [GPU-driven 1M receipt](../tessera-eframe-window-unlocked-v1/gpu-driven-1m/receipt.json)
(sha256 `3c5659a0…`). The older blocked
[tessera-eframe-window-v1 receipt](../tessera-eframe-window-v1/receipt.json) was not edited.

After the console unlocked, the real `foreplay-editor --gui` eframe window (2880×1732) was captured.
The first unlocked retry still timed out with 640/640 surface acquires Occluded (window behind the
frontmost app); the capture probe now sets `with_always_on_top()` and sends one
`ViewportCommand::Focus`, after which 2 early Occluded acquires are followed by a successful
acquire, present and an `egui::Event::Screenshot` (no OS `screencapture`;
`os_screen_recording_used=false`).

| what | measured |
|---|---|
| gate-sphere path | `ViewMode3D::TesseraVisBuf`, same-device `Existing` wgpu handoff (instance/adapter/device/queue same), host installed |
| gate-sphere zero-copy | **zero_copy_present_frames=3** at the screenshot request (4 rendered, 1 CPU presentation readback, 1 native texture registration, 0 stale releases, `native_present_error=null`), `g3o_actual_eframe_window_zero_copy_verified=true` |
| gate-sphere screenshot | `ViewportCommand::Screenshot` → `egui::Event::Screenshot`, 2880×1732, 2,658,650 B, sha256 `fdc242da2d1ddbd12020188ba0970ceb65c8797addcbe8804f6ca3ff48cd79dd` |
| GPU-driven 1M scene | persistent `tessera_displaced_sphere` node via `EditorCommand::InsertNode`: 1,006,560 triangles / 505,421 vertices, 20,997-cluster DAG (4 LOD), 1 build, 3 frames, 3 CPU presentation readbacks, indirect raster `[20997,1,1]` |
| GPU-driven 1M window screenshot | 2880×1732, 2,431,555 B, sha256 `b0653f18923159b62e799ba8d7eec762ed2e46f9991cabed7fe088d82699a57e`; **presentation via CPU copy** (`ColorImage` → egui `TextureHandle`): `zero_copy_present_frames=0`, `g3o_actual_eframe_window_zero_copy_verified=false`, `tessera_view.available=false` |

**Exact scope of T01-12 PASS.** The zero-copy claim is the **gate-sphere** TesseraVisBuf window
receipt. The **GPU-driven 1M** window screenshot is a real-window capture of that view but it
presents through the CPU presentation copy, not the same-device zero-copy bridge. No interactive
input was exercised; counters are per UI pass and not a timing claim; `validation_render_scopes=0`;
both receipts record `t01_closed=false`. T01-13 (non-Apple backend) remains NOT_MEASURED, so T-01
is still NOT CLOSED.
