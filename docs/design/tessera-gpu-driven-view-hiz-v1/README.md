# Tessera G3x — conservative Hi-Z bound into the GPU-driven editor view (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave L **G3x** — bind conservative Hi-Z depth pyramid into the GPU-driven editor view
**Status:** opt-in conservative Hi-Z occlusion now runs inside the real
`ViewMode3D::TesseraVisBufGpuDriven` editor view. A previous frame's compressed-VisBuf depth
output is converted to standard depth, uploaded through an `R32Float` texture + full-screen
`@builtin(frag_depth)` pass into a `Depth32Float` source, reduced by `NaniteHiZPyramid` and
bound with `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz`. On Apple M5 / Metal, the
real headless editor UI path at 1440×900 UI / 512×300 view with the 1M-triangle displaced sphere
instanced twice (front occluder 20 m closer): **5,012 → 2,282 selected clusters (−54.47%)**,
**640,673 → 291,865 selected triangles (−54.44%)**, visited **23,213 → 15,695 (−32.39%)**,
cull workgroups **364 → 246 (−32.42%)**, `hiz_tested 15,173 / hiz_culled 5,998 / hiz_skipped 0`.
Correctness: Hi-Z selection ⊆ plain selection; **0** depth / rgba8 / resolved-identity
mismatches over **77,263** covered pixels; GPU Hi-Z == CPU mirror (selection + level stats);
**1,046,424** vertices of all **2,730** omitted clusters are behind the captured depth with
**0** false culls; steady Hi-Z 16-frame window: **0 depth captures, HAL delta 0**, 44
per-frame validation scopes clean. `t01_closed = false`.

Authoritative numbers: [`receipt.json`](receipt.json) (SHA-256 in [`receipt.sha256`](receipt.sha256)).
Source: `crates/foreplay-editor/src/tessera_gpu_driven_view.rs`,
`crates/foreplay-editor/src/tabs/viewport_3d.rs` (opt-in env flag + parser), new example
`crates/foreplay-editor/examples/tessera_gpu_driven_view_hiz_capture.rs`, this doc + receipt.

## 1. What landed

### 1.1 View Hi-Z state and API (`tessera_gpu_driven_view.rs`)

`TesseraGpuDrivenViewState` gains an opt-in `hiz: Option<TesseraGpuDrivenHiZState>` (default
`None` → the existing plain hierarchy cull is unchanged):

* `enable_hiz_occlusion(device) -> Result<(), String>` — allocates the view-sized
  `Depth32Float` source texture, an `R32Float` upload texture, the depth-write render pipeline
  and `NaniteHiZPyramid` (power-of-two mips; 512×300 → 512×256, 10 mips). If a frame has already
  been rendered it immediately captures that frame's depth as the previous-frame depth (one
  readback). Calling it again is a no-op.
* `disable_hiz_occlusion()`, `hiz_enabled()`.
* `hiz_stats() -> TesseraGpuDrivenHiZStats` — enabled/depth-valid, depth bias, source/pyramid
  dimensions/mips, `depth_captures`, `hiz_cull_frames`, `plain_cull_frames`, `pyramid_builds`,
  `view_invalidations`, `last_capture_ms`.
* `set_hiz_depth_bias(f32)` (default `TESSERA_GPU_DRIVEN_HIZ_DEPTH_BIAS =
  DEFAULT_HIZ_DEPTH_BIAS = 5e-4`), `invalidate_hiz_depth()`.
* `hiz_source_view_proj() -> Option<Mat4>` and
  `verification_hiz_cpu_pyramid(device) -> CpuHiZPyramid` (verification-only, reads every GPU
  mip for the CPU Hi-Z oracle).

The opt-in flag is `FOREPLAY_TESSERA_GPU_DRIVEN_HIZ=1` (also `true`/`on`/`yes`/`hiz`) read by
`viewport_3d::tessera_gpu_driven_hiz_from_env()` when the persistent view is built;
`parse_tessera_gpu_driven_hiz_flag()` is the pure parser. Unset = default off, so a normal
editor launch is unchanged. A caller can call `enable_hiz_occlusion` directly (the example does).

### 1.2 One frame with Hi-Z

`submit_draw` still records everything in **one** command encoder / submission:

1. If Hi-Z is enabled and the captured depth's source `view_proj` is **bit-identical** to the
   current camera `view_proj`, and the pyramid is dirty (first use after a capture), encode
   `NaniteHiZPyramid::encode_build` (`cs_hiz_from_depth` + 9 downsample mips) into the same
   encoder, then call
   `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz(device, queue, &mut encoder, &params,
   &pyramid, source_view_proj, depth_bias)` (G3t API, unchanged core).
2. Otherwise the frame runs the existing `encode_cull` (plain) — this is the default and also
   the first frame after enable/camera change.
3. The rest of the frame is unchanged: `HardwareCompressedVisBufRenderer::encode_gpu_driven_frame`
   (produce → clear → indirect raster → finalize → indirect HW fallback → shade) +
   `composite_into_view`.
4. After submission, only when Hi-Z is enabled and no valid depth matches this frame's
   `view_proj`, the view captures this frame's depth for the **next** frame
   (`capture_hiz_depth_from_last_frame`). A steady Hi-Z frame performs **no** capture/readback.

The depth source is the existing VisBuf depth output API: `HardwareCompressedVisBufRenderer::
read_back_frame` → `CompressedVisBufFrameOutput::depth_bits`, which is the portable 32-bit
**reverse-Z** depth (`0` = sky, larger = nearer). `capture_hiz_depth_from_last_frame` converts
each pixel to standard near-to-far depth (`1 - z`, NaN → 1.0 far), uploads it into an `R32Float`
texture (`queue.write_texture`; wgpu forbids `write_texture` into `Depth32Float`), and a
3-vertex full-screen fragment pass writes it into the `Depth32Float` source via
`@builtin(frag_depth)`. `NaniteHiZPyramid` then reduces it with max mips and the G3t predicate
`z_min > hiz_max + depth_bias` prunes occluded subtrees. Sky (`1.0` after conversion) never
occludes.

Because `read_back_frame` uses six staging buffers, it is deliberately **not** on the steady
draw path: it runs once on enable (capturing the frame already rendered) and once after a
camera change, then the depth is reused while the view is stationary. Measured one-time
capture wall: **2.08 ms** for 512×300.

### 1.3 Conservative rule — no temporal reprojection claimed

The pyramid is consulted only when the current `view_proj` is **bitwise identical**
(`f32::to_bits`) to the view-projection that produced the captured depth
(`TesseraGpuDrivenViewState::same_view_proj`). Any camera change therefore fails the guard: that
frame culls plain, captures its depth, and the next frame resumes Hi-Z. `view_invalidations`
counts those plain frames. The unit test covers this: after a camera move
`plain_cull_frames` becomes 1, `view_invalidations` 1, `depth_captures` 2, then Hi-Z resumes
without further captures. The view rebuild path (draw-item digest change) creates a fresh view
with no depth, so the first frame after a rebuild is plain and captures. An external instance
change without a rebuild must call `invalidate_hiz_depth()`.

Scene/camera are static in the capture, so the captured previous-frame depth is the same view's
depth; no previous-frame temporal disocclusion validity is claimed or exercised.

### 1.4 What the Hi-Z test does (unchanged G3t kernel)

A frustum-surviving hierarchy node projects its world AABB (from its world sphere) with the
Hi-Z `view_proj`; near-plane crossing / off-screen / depth outside `[0,1)` is skipped (never
culled). A clamped screen box picks a mip spanning ~2 texels, loads all intersecting texels and
compares the box's nearest NDC depth with their max + bias. A rejected subtree is pruned and
the shared `hiz_culled` per-level counter increments. This capture had 0 skips.

## 2. Measured — Apple M5 / Metal, 1440×900 UI / 512×300 view

Real headless editor UI: 6 `app.render_ui` frames (1 empty prime; frames 1–2 plain baseline;
after frame 2 the resident view enables Hi-Z and captures frame 2's depth; frames 3–5 run the
Hi-Z cull). `ui_frames_with_hiz = 3`, UI `hiz_cull_frames = 3`, `plain_cull_frames = 0`,
`depth_captures = 1`. Then the example takes the persistent view out for a controlled A/B at
one fixed camera/time, the CPU oracle, an independent scan and the steady windows.
Selection/DAG: 1,006,560 tris / 505,421 verts per instance, 20,971-cluster DAG / 4 LOD
`[7923, 4647, 4276, 4125]`, identity pool 20,971 headers / 45,884,176 B (3.0852×), work-item
capacity 41,942, 10 compute dispatches/frame (4 hierarchy cull + produce 656 wg + clear +
indirect raster + finalize + indirect HW fallback + shade).

### 2.1 Selection reduction (same camera, same frame; A/B direct view frames)

| metric | no Hi-Z | Hi-Z | reduction |
|---|---:|---:|---:|
| selected clusters | 5,012 | **2,282** | **54.47 %** |
| selected triangles | 640,673 | **291,865** | **54.44 %** |
| hierarchy nodes visited | 23,213 | **15,695** | **32.39 %** |
| cull workgroups (actual) | 364 | **246** | **32.42 %** |
| selected by LOD `[0,1,2,3]` | `[2937, 324, 116, 1635]` | `[1736, 100, 34, 412]` | |
| cull workgroups by LOD | `[117, 61, 57, 129]` | `[59, 30, 28, 129]` | |
| raster dispatch args | `[5012, 1, 1]` | `[2282, 1, 1]` | |
| culled by Hi-Z (`hiz_culled_by_lod`) | — | **5,998** `[608, 56, 27, 5307]` | |
| `hiz_tested` / `hiz_culled` / `hiz_skipped` | — | **15,173 / 5,998 / 0** | |
| covered pixels | 77,263 | 77,263 | 0 diff |

`hiz_tested` is lower than nodes visited because the test runs after the frustum / LOD /
backface gates. Proven: `hiz_selection_is_subset_of_baseline = true`, producing
2,282 work items, 0 overflow, raster indirect `[2282,1,1]`; `produced.produced_count ==
selected_count == 2,282`.

### 2.2 Correctness (all checks pass)

| check | result |
|---|---:|
| Hi-Z selection ⊆ same-view plain selection | **true** (2,730 dropped clusters) |
| depth mismatch pixels (including sky) | **0** (hash `0xb165bfa38025be1c` both) |
| rgba8 mismatch pixels | **0** (hash `0xb9b2bf97c19b8578` both) |
| resolved identity mismatch pixels | **0** (hash `0xc1d4d039a93f08bb` both) |
| covered pixels equal | **77,263 == 77,263** |
| GPU Hi-Z == CPU `hierarchical_cull_clusters_top_down_hiz` (keys, nodes visited, per-level stats, tris) | **true** |
| GPU plain == CPU `hierarchical_cull_clusters_top_down` (keys, nodes, per-level stats) | **true** |
| CPU oracle pyramid | 10 mips read back from the live GPU pyramid; `source_view_proj == current` |
| independent vertex-level scan: omitted vertices in front of depth | **0 / 1,046,424** (2,730 omitted clusters) |
| independent scan bits: kept clusters checked / all vertices behind depth (conservative slack) | 2,282 / 58 |
| composite texture == output frame (Hi-Z and baseline) | **true** |
| wgpu Validation scopes / errors | 44 / none (creation + whole UI loop clean; 4 UI + A/B + steady frames) |
| no-occluder control (single sphere, unit test) | **0 culls**, selection keys identical (`hiz_tested > 0`) |

The identity check resolves per-pixel identity through the depth-resolved
`work_item_indices` → produced work item → `(instance, cluster)` plus the payload's `prim` — the
raw packed payload's meshlet bits encode the compacted work-item slot and legitimately change
when a selection compacts differently, so they are not compared directly.

The independent scan does not reuse the Hi-Z predicate: for every plain-cut cluster the Hi-Z cut
omits, it projects all its triangle vertices with the same `view_proj` (applying the instance
model matrix) and requires each vertex's standard NDC depth to be behind the converted
previous-frame depth at that pixel. 1,046,424 vertices were checked, 0 in front → no false cull.

### 2.3 Steady state and timing

3 warm-up + 16 measured `render_frame_gpu_only` frames per window (no presentation copy):

| window | depth captures | HAL delta sum | host encode+submit median / p95 (ms) |
|---|---:|---:|---:|
| Hi-Z enabled (same camera, valid depth) | **0** | **0** | **0.794 / 1.174** |
| plain-cull control (Hi-Z disabled) | — | **0** | **0.491 / 0.848** |

Both windows had `hiz_window_frames = 16` Hi-Z culls with no depth capture/readback; all HAL
counters (buffers, textures, views, bind groups/layouts, pipelines, layouts, shader modules,
memory) were 0 delta. The G3t `encode_cull_with_hiz` API creates one temporary bind group per
Hi-Z call (no bound-Hi-Z hierarchy API yet) — it does not produce a steady HAL delta, but it is
an allocation in the API that the next slice could remove. One-time depth capture: **2.08 ms**
(6-staging readback + conversion + upload + depth-write pass; one per view/camera change).
UI frames: first 1M frame **5.06 s** (one-time DAG + identity pool build), remaining UI frames
median **57.5 ms**. Host wall only — **not GPU frame time**; timings are a single run and vary
(e.g. an earlier run had higher p95 on both windows).

## 3. Tests run

`CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-view-target` (Apple M5 / Metal, 2026-12-22):

```sh
cargo test -p foreplay-editor --lib tessera_gpu_driven_view::tests::gpu_driven_view_hiz -- --test-threads=1
#   gpu_driven_view_hiz_previous_depth_reduces_selection_and_never_false_culls  ... ok
#   (small 64x72 x2 sphere scene: baseline 116 clusters / 14,816 tris -> 112 / 14,304;
#    hiz tested 294, culled 7, skipped 0; pixels/depth/identity equal; CPU Hi-Z oracle equal;
#    camera change -> 1 plain frame, recapture, then Hi-Z resumes)
cargo test -p foreplay-editor --lib tessera_gpu_driven_view::tests -- --test-threads=1
#   8 passed, 0 failed, 1 ignored (the ignored one is the existing release-only 1M G3u test):
#   includes gpu_driven_hiz_view_proj_guard_is_bitwise and the new
#   gpu_driven_view_hiz_no_occluder_control_keeps_identical_selection (single sphere:
#   hiz_tested > 0, hiz_culled 0, selection keys == plain baseline).
cargo test -p foreplay-editor --lib tessera_gpu_driven_view_mode -- --test-threads=1   # 1 passed
cargo test -p foreplay-editor --lib tessera_view::tests -- --test-threads=1            # 7 passed (flat view)
```

All existing editor view tests still pass — the plain path is unchanged (Hi-Z defaults off)
and the existing flat view is untouched.

Capture (writes this directory's receipt + PNGs):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hiz-view-target \
  cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_hiz_capture -- \
  --out docs/design/tessera-gpu-driven-view-hiz-v1
```

## 4. Captures / artifacts

| file | role |
|---|---|
| `editor_ui_hiz.png` | 1440×900 headless editor-UI frame in `ViewMode3D::TesseraVisBufGpuDriven` with Hi-Z enabled (status bar `Tessera-VisBuf-GPU-driven`) |
| `baseline_no_hiz.png` | 512×300 plain-cull baseline frame (same camera/time) |
| `hiz_view.png` | 512×300 Hi-Z frame (bit-identical pixels to baseline) |
| `hiz_depth.png` | Hi-Z frame reverse-Z depth visualisation |
| `pixel_diff.png` | baseline vs Hi-Z depth/rgba/resolved-identity diff (all black = identical; 0 mismatches) |
| `receipt.json` | authoritative metrics (adapter, scene, Hi-Z state, selection, correctness, CPU oracle, independent scan, steady HAL/timing, validation) |
| `receipt.sha256` | receipt digest |

## 5. Limits / exact missing pieces

1. **Depth source is a previous-frame readback.** `capture_hiz_depth_from_last_frame` calls
   `HardwareCompressedVisBufRenderer::read_back_frame` (6 staging buffers: rgba8, depth,
   payload, work-item index, routing, HW counters) and re-uploads the depth. This is a first
   integration step, not a GPU-side depth→Hi-Z chain without readback. It runs only once per
   view on enable and once after a camera change (not per steady frame). A future slice could
   build the Hi-Z from the renderer's `depth_buf` on the GPU / by a new depth-only output path.
2. **Bitwise view-projection guard, no temporal reprojection.** Reuse requires exactly the same
   `view_proj` that produced the depth; a camera move costs one plain frame + recapture. Moving
   cameras do not share Hi-Z via reprojection and temporal disocclusion validity is not claimed.
3. **Scene change without a view rebuild** needs `invalidate_hiz_depth()`; a rebuild resets Hi-Z
   (first frame plain, then captures).
4. **Hi-Z uses the unchanged G3t hierarchy API.** `encode_cull_with_hiz` creates a temporary
   bind group per call; the pyramid build pass creates a bind group per rebuild. No persistent
   bound-Hi-Z hierarchy API (the flat culler has `bind_hiz`/`encode_cull_bound_hiz`). Steady
   HAL delta is 0 (temporary resources are freed), but the per-call creation remains.
5. **Depth bias is the G3t default 5e-4 in standard near-to-far NDC.** The editor viewport
   camera uses near 0.1 / far 1000, which makes the bias relatively large; the measured scene
   therefore puts the occluder 20 m in front of the back sphere (a closer aligned field would
   cull less). `set_hiz_depth_bias` is exposed but this capture uses the default. Per-pixel
   comparison/triangles not an absolute timing statement.
6. **Headless capture, one adapter, synthetic scene.** No on-screen desktop window; presentation
   is the editor's CPU presentation copy (bridge texture → `ColorImage` → egui `TextureHandle`),
   not zero-copy present. Two instances of one shared 1M DAG geometry injected into
   `frame_input.draw_items` after the empty prime (no persistent scene-node source; multi-mesh
   hierarchy traversal not implemented). One hardware adapter (Apple M5 / Metal); host wall
   only, not GPU frame time; a single release run.
7. `kept_clusters_all_vertices_behind_depth = 58` is conservative slack measured by the
   independent vertex scan (the AABB/mip predicate kept clusters that were fully behind the
   captured depth at their vertices), not a claim that the predicate is tight.
8. `t01_closed = false` — this is a first conservative Hi-Z integration into the editor view,
   not a main-view closure.

## 6. Files

| file | change |
|---|---|
| `crates/foreplay-editor/src/tessera_gpu_driven_view.rs` | Hi-Z state structs (`TesseraGpuDrivenHiZState`, `TesseraGpuDrivenHiZStats`), `enable/disable_hiz_occlusion`, `hiz_stats`, `set_hiz_depth_bias`, `invalidate_hiz_depth`, `hiz_source_view_proj`, `verification_hiz_cpu_pyramid`, `capture_hiz_depth_from_last_frame` (+ R32Float upload → frag-depth `Depth32Float` pass), `submit_draw` Hi-Z branch+capture, two tests |
| `crates/foreplay-editor/src/tabs/viewport_3d.rs` | `tessera_gpu_driven_hiz_from_env` + `parse_tessera_gpu_driven_hiz_flag`; enable Hi-Z when the persistent GPU-driven view is built if the env flag is set (default off) |
| `crates/foreplay-editor/examples/tessera_gpu_driven_view_hiz_capture.rs` | **new**: real editor UI capture + controlled A/B + CPU Hi-Z oracle + independent vertex scan + steady windows + receipt/PNG writer |
| `docs/design/tessera-gpu-driven-view-hiz-v1/README.md` | this document |
| `docs/design/tessera-gpu-driven-view-hiz-v1/receipt.json`, `receipt.sha256`, `*.png` | measured receipt / digest / captures |

Not changed: `nanite_cluster_gpu.rs` (only the G3t API is called), `nanite_compressed_visbuf.rs`
(only existing `read_back_frame`/depth output is used), `tessera_view.rs` (flat view). Note:
`crates/foreplay-render/src/zero_copy_viewport.rs` line 268 got a one-line compile fix
(`get_mapped_range().map_err(...)?`) because a concurrent Wave L c02 readback refactor left it
non-compiling; not part of the Hi-Z change.
