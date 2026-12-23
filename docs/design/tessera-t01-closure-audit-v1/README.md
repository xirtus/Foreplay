# Tessera T-01 closure audit — Wave M G3y

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave M **G3y** — re-evaluate every T-01 closure condition against current evidence.
**Authority:** [`gates.json`](gates.json) (machine-readable clause table, hashes, source anchors) ·
[`manifest.json`](manifest.json) · read-only verifier [`scripts/verify_tessera_t01_closure_audit.py`](../../../scripts/verify_tessera_t01_closure_audit.py).

## Verdict

**T-01 is NOT CLOSED.** Thirteen audited clauses: **7 PASS, 3 PARTIAL, 0 FAIL, 3 NOT_MEASURED**.

| # | Clause | Verdict | Bottom line |
|---|---|---|---|
| T01-1 | real mesh submitted to the real editor main view | **PASS** | Persistent 1M-triangle `IrScene` node → real `ForeplayEditorApp` viewport path → `TesseraVisBufGpuDriven`; 6 normal UI frames with ticks + forced resync, 1 view build, 1 draw item. Headless, procedural mesh (see gaps). |
| T01-2 | GPU indirect tessera dispatch | **PASS** | 4 indirect hierarchy culls (201 GPU workgroups) → GPU-produced work items (3,787) → indirect SW raster `[3787,1,1]`; CPU selected ids uploaded 0. |
| T01-3 | actual API draw/dispatch counts | **PARTIAL** | Per-pass counts are real, but the receipt's `total_compute_dispatches_per_frame: 10` **omits 3 prepare dispatches; actual is 13** (plus composite). |
| T01-4 | depth/ID/payload agreement against a reference | **PASS** | 31,027/31,027 px; 0 depth / rgba8 / resolved-identity mismatches vs CPU-bridge oracle; hashes equal; legacy control IoU 0.9999678. Raw arrays differ only by atomic slot order. |
| T01-5 | no CPU geometry readback in steady state | **PASS** | 3 warmup + 16 measured `render_frame_gpu_only` frames; no readback call on that path; HAL delta 0; `presentation_readbacks` stays 7 (7 UI frames). Caveat: the `readbacks_in_window: 0` receipt field is a literal, not a counter. |
| T01-6 | visible pixels | **PASS** | 31,027 / 153,600 px (20.1999 %) covered; captured PNGs exist at 512×300 and 1440×900. Headless, not presented on-screen. |
| T01-7 | zero GPU validation errors | **PASS** | Creation scope + whole-loop scope + 25 per-frame scopes all clean; fresh re-run reproduced. Scopes are capture-only instrumentation (default editor is not instrumented). |
| T01-8 | before/after frame receipt | **PARTIAL** | GPU frame + legacy control + oracle frames saved and compared; but this is a legacy-control pair, not a same-view off→on before/after; control uses the reduced G3i config; no window screenshot. |
| T01-9 | 1M+ actual source scene | **PASS** | 1,006,560 tris / 505,421 verts / 20,971 clusters / 4 LOD in the scene node; selected cut is **3,787 clusters / 480,086 tris** (not all 1M rasterized in this view); compressed 45,884,176 B = 3.085×. |
| T01-10 | hero asset class | **NOT_MEASURED** | Only the procedural displaced sphere; no imported/authored hero asset or multi-mesh. |
| T01-11 | perf: p95 total frame no worse than the current path | **PARTIAL** | Standalone 1024×576 G3m benchmark exists (visbuf CPU submit median 0.688 vs 50.715 ms; heavily loaded host, secondary GPU timestamps). No main-view/presented total-frame p95; view timing is host encode+submit only. |
| T01-12 | windowed / presented (on-screen) status | **NOT_MEASURED** | Real eframe window opened, same-device host installed, 480 UI passes, **surface acquire `Occluded` 479/479**, no `queue.present`, no screenshot; console still locked. GPU-driven view has no zero-copy present route (CPU pixel copy per displayed frame). |
| T01-13 | non-Apple backend or explicit unsupported fallback | **NOT_MEASURED** | Apple M5 / Metal only. No Vulkan/D3D12/WebGPU pass and no explicit fallback receipt. |

Every receipt involved still records `t01_closed=false` / `desktop_window_screenshot=false`.
No closure claim is made; do not flip the scorecard row `tessera.t01_closure` to PASS.

## Gate text under evaluation

[T-01 P0 row](../continuum-tessera-rea-completion-report.md#L87):

> A real mesh is submitted to the main view through GPU indirect tessera dispatch; no CPU
> geometry readback in steady state; visible pixels; zero GPU validation errors; before/after
> frame receipt

[Wave 1 Tessera gates](../continuum-tessera-rea-completion-report.md#L229-L231):

> First deliverable: upload one real authored mesh, build its DAG, GPU cull, raster, resolve,
> shade and present it into the main view with a legacy control.
>
> Closure gates: real mesh (start with 1M+ triangles, then a hero asset class); actual API
> draw/dispatch counts; zero GPU validation errors; no steady-state CPU geometry readback;
> depth/ID/payload agreement against a reference; visible frame captured; p95 total frame no
> worse than the current path; both macOS/Metal and at least one non-Apple backend either pass
> or report an explicit unsupported fallback. Do not count test-only renders, count fields or
> editor metadata as the gate.

The exact quotes are pinned in `gate_source` in [`gates.json`](gates.json).

## What is actually established (headless editor view)

Primary evidence: [G3w receipt](../tessera-gpu-driven-mainview-1m-scene-v1/receipt.json)
(SHA-256 `c79645e1…cbb0c`), [G3w README](../tessera-gpu-driven-mainview-1m-scene-v1/README.md),
[G3u receipt](../tessera-gpu-driven-mainview-1m-v1/receipt.json).

* **Persistent scene node.** `MeshInstance3D` node inserted via `EditorCommand::InsertNode`
  before UI frame 0; the `.fscn` is 309 B and stores only
  `polyamour_primitive="tessera_displaced_sphere"`, stacks 700, slices 720, radius 5.0 — no
  mesh arrays. It round-trips and is resolved by the normal scene-sync path, not draw-item
  injection. After the real ticks and the forced resync: 1 draw item, 1 view build, 7 UI
  frames, 26 frames rendered including the steady window.
* **Mesh/DAG.** 505,421 vertices, 1,006,560 triangles → 20,971 clusters / 4 LOD
  (`[7923, 4647, 4276, 4125]`), 16,846 edges, 4,125 roots, 7,923 leaves,
  `validate_cluster_dag` OK.
* **GPU-driven selection.** 4 per-LOD **indirect** hierarchy cull dispatches, actual GPU
  workgroups `[68, 35, 33, 65]` = 201 (static capacity 329) → 3,787 selected clusters /
  480,086 triangles → 3,787 GPU-produced work items (0 overflow, CPU ids uploaded 0) →
  **indirect SW raster** `[3787,1,1]` → 13 compute dispatches per frame (corrected from
  the receipt's 10; see finding 1) → **31,027 covered pixels**.
* **Oracle parity.** 31,027/31,027 covered pixels; 0 depth / rgba8 / resolved-identity
  mismatches; identity `0xc89e5f44120e9c1d`, depth `0xc476f487d3e112f7`,
  rgba8 `0x30047b2db2f28cae` GPU == oracle; `composite_texture_equals_output_frame = true`.
  Raw payload / work-item-order arrays are not equal (atomic slot order) but canonical
  identity is. Legacy control: both 31,027, only-GPU 0 / only-legacy 1,
  IoU 0.9999677710455073, depth p95 1.19e-7 NDC.
* **Steady window.** 3 warmup + 16 measured `render_frame_gpu_only`; HAL delta sum 0 across
  all 13 counters; no readbacks on the draw path; `presentation_readbacks=7` equals the 7
  displayed UI frames (the 19-frame draw-only window adds none); verification readbacks only
  after the window.
* **Validation.** creation scope + whole-loop scope + 25 per-frame wgpu `Validation` scopes
  all clean (null errors). 25 = 6 remaining UI frames + 3 warmup + 16 measured; the first UI
  frame is covered by the whole-loop scope.
* **Artifacts.** `gpu_driven_view_1m.png` (512×300, 31,027 covered px),
  `oracle_control_1m.png` (same SHA-256), `legacy_control_1m.png`, `gpu_driven_depth_1m.png`,
  `editor_ui_gpu_driven_1m.png` (1440×900 editor UI), `tessera_1m_scene.fscn`, `receipt.json`
  — all in [the G3w directory](../tessera-gpu-driven-mainview-1m-scene-v1/).

## Corrections and evidence-quality findings

1. **Dispatch total is undercounted by 3 (T01-3).** The G3w/G3u receipts compute
   `view.total_compute_dispatches() = cull_dispatch_count() + 6 = 4 + 6 = 10`
   ([tessera_gpu_driven_view.rs](../../../crates/foreplay-editor/src/tessera_gpu_driven_view.rs)).
   `cull_dispatch_count()` counts only the per-LOD indirect cull passes. The indirect
   `encode_cull_internal` also encodes **three** one-workgroup
   `cs_hierarchy_prepare_dispatch` passes after LOD 3, 2 and 1
   ([nanite_cluster_gpu.rs](../../../crates/foreplay-render/src/nanite_cluster_gpu.rs),
   `prepare_dispatch_count() == 3`; the [G3r README](../tessera-gpu-hierarchy-indirect-v1/README.md)
   itself says 4 cull + 3 prepare = 7 per cull). **Actual = 4 cull + 3 prepare + produce +
   clear + raster + finalize + HW fallback + shade = 13 compute dispatches/frame**, plus the
   composite pass. The per-pass numbers are right; only the summary total/`count_formula`
   omits the prepares. (No effect on selection/pixels; it does affect the "actual API
   draw/dispatch counts" gate.)
2. **`steady_state.readbacks_in_window: 0` is a literal** in the capture example
   (`tessera_gpu_driven_view_1m_scene_capture.rs:1477`), not a device counter. What supports
   the claim: `render_frame_gpu_only` contains no readback call; `presentation_readbacks`
   stays 7 after the 19-frame window; HAL delta 0; verification readbacks are after the
   window. A real readback counter would make T01-5 airtight.
3. **No zero-copy present for the GPU-driven view.** `draw_tessera_gpu_driven_viewport`
   consumes `view.last_frame_rgba` from `render_frame → read_texture_rgba8` — a CPU pixel
   presentation copy every displayed frame. The same-device zero-copy `egui_wgpu` host route
   exists for the flat `ViewMode3D::TesseraVisBuf` only. The G3o window exercised the flat
   view (240-tri gate sphere), not this GPU-driven 1M view.
4. **Scorecard row is stale.** [scorecard.json](../continuum-scorecard-v1/scorecard.json)
   `tessera.t01_closure` is pinned to `tessera-eframe-host-v1` (168-tri same-device headless
   host) and still lists pre-G3w limitations ("no DAG/hierarchical culling … no 1M-triangle
   gate"). Its verdict is `NOT_MEASURED`; it must not be flipped to PASS, but it should be
   refreshed to reference the Wave L receipts/this audit.
5. **Optional Hi-Z and RenderPass are not part of this path.** [G3x Hi-Z](../tessera-gpu-driven-view-hiz-v1/receipt.json)
   is opt-in, off in this capture, and its receipt injected two instances after an empty
   prime (pre-dates the persistent scene node). [G3v RenderPass](../tessera-main-view-renderpass-v1/receipt.json)
   is opt-in and wired only into the flat `ViewMode3D::TesseraVisBuf` with 168/170-tri
   scenes, not the GPU-driven 1M view. Neither closes T-01; they are separate evidence.
6. **T-A ≠ T-01.** `tessera-gate-t-v1` has `ta_closed=true` for the earlier flat 168-tri gate
   capture; its own receipt says `t01_closed=false`.

## Windowed / presented status (explicitly not claimed)

The only real eframe window attempt is [G3o](../tessera-eframe-window-v1/receipt.json):
the `Foreplay Sandbox` window opened (2880×1732 inner px @2×, visible), the
`WgpuSetup::Existing` same-device handoff was accepted, and the real window reached
`ViewMode3D::TesseraVisBuf` for 480 UI passes (1 build, 1 CPU presentation copy, 479
app-side zero-copy passes, no error). But wgpu surface acquire returned **`Occluded`
479/479** (0 other), so egui-wgpu skipped the frame — no successful acquire, no
`begin_pass`, no `queue.present`, no screenshot (requested at UI pass 4, never arrived),
`status=timeout` after 20.0 s. Gate flags:
`g3o_actual_eframe_window_opened=true`,
`g3o_same_device_host_installed_in_window=true`,
`g3o_actual_eframe_window_zero_copy_verified=false`,
`g3o_window_screenshot_captured=false`, `t01_closed=false`.
The cause recorded and re-probed at audit time (2026-12-22 04:30:55 CST,
[`screen_lock_reprobe.txt`](screen_lock_reprobe.txt)): `CGSSessionScreenIsLocked=1`.

**There is no presented on-screen frame for any Tessera view, and none at all for the
GPU-driven 1M view.** The 1M receipt records `desktop_window_screenshot=false` and
`presentation_readbacks=7` for its 7 headless UI frames. Do not describe the 1440×900
headless egui capture as a desktop window.

## Fresh re-check (cheap confirmation, no code change)

Re-ran the already-built release binary (its recorded source hashes equal the G3w manifest)
into a new `/tmp` directory, not overwriting checked-in evidence:

```sh
/tmp/foreplay-tessera-1m-scene-target/release/examples/tessera_gpu_driven_view_1m_scene_capture \
  --out /tmp/tessera-t01-recheck      # exit 0, 8.56 s wall
```

[`recheck/receipt.json`](recheck/receipt.json) (SHA-256 `41f86654…`) reproduces the
checked-in values: all_checks_pass=true, t01_closed=false, desktop_window_screenshot=false,
31,027 covered px, 0/0/0 oracle mismatches, 3,787 clusters / 480,086 tris, 25 per-frame
validation scopes, HAL delta sum 0, `presentation_readbacks=7`, `draw_only_frames=19`.
All five PNG SHA-256 hashes and the `.fscn` SHA-256 are byte-identical to the checked-in
files. Host-wall timing on the less-loaded re-run: first UI frame 5.82 s (was 13.56 s),
remaining UI frames median 51.69 ms (was 83.75 ms), steady encode+submit median 0.715 ms /
p95 3.498 ms (was 0.931 / 32.897 ms) — still host wall, not GPU time.

## What remains

* **Presented window**: unlock the macOS console and rerun the G3o eframe window probe
  (the env hooks and `FOREPLAY_WINDOW_CAPTURE_*` exist); it still only covers the flat
  `TesseraVisBuf` view. Then wire the GPU-driven view to the same-device zero-copy present
  route and capture a 1M frame on-screen.
* **Hero asset class**: build an imported/authored mesh through this path (procedural
  displaced sphere only so far); a multi-mesh DAG if a general scene is claimed.
* **Main-view perf**: p95 total-frame comparison vs the existing path at the same scene,
  camera and resolution on an idle host; the G3m standalone benchmark is not the editor
  frame and was run under load ~100–122 with secondary Metal timestamps.
* **Second backend**: a non-Apple pass, or an explicit unsupported-fallback receipt.
* **Before/after**: a same-view off→on (legacy default viewport vs Tessera) pair rather
  than the reduced-config legacy control only.
* **Housekeeping**: correct the 10→13 dispatch total in G3w/G3u (or state the formula
  excludes prepare dispatches); optionally replace the literal `readbacks_in_window: 0` with
  a real counter; refresh the stale `tessera.t01_closure` scorecard row to the current
  receipts.

## Method / reproduce

This audit is a **read-only re-evaluation** plus one fresh run of an existing binary and a
fresh screen-lock probe. No feature or renderer code was changed. Pinned evidence hashes and
source anchors: [`gates.json`](gates.json).

```sh
python3 scripts/verify_tessera_t01_closure_audit.py      # exit 0 if gates + evidence are consistent
cargo run --release -p foreplay-editor \
  --example tessera_gpu_driven_view_1m_scene_capture -- --out /tmp/tessera-t01-recheck
python3 scripts/verify_tessera_t01_closure_audit.py      # (no GPU needed; re-checks hashes/values)
```

## Files

| file | role |
|---|---|
| `README.md` | this audit report |
| `gates.json` | 13-clause verdict table, evidence values, gaps, corrections, hashes, source anchors |
| `manifest.json` | file digests for this audit directory |
| `recheck/receipt.json`, `recheck/run.log` | fresh re-run of the G3w 1M-scene capture |
| `screen_lock_reprobe.txt` | fresh read-only `CGSessionCopyCurrentDictionary` lock probe (locked=1) |
| `../../../scripts/verify_tessera_t01_closure_audit.py` | read-only fail-closed verifier |

Not changed: all Tessera/Continuum feature code, all prior receipts/READMEs, the closure
board, the scorecard.
