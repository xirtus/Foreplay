# MatSynth trim — PlayerRuntime trim-material route v1 (Wave F G2c)

**Date:** 2026-12-21  
**Mode:** ENGINE R&D — Wave F **G2c** of the [closure board](../continuum-tessera-closure-board.md)  
**State:** **PASS — 12/12 checks** in [receipt.json](receipt.json). A loaded
`TrimMipTailMaterialSet` is now owned by the public `PlayerRuntime`; the runtime's own
`unified_scene_input` builder appends one trim quad bound to the set's cached
`Arc<ImportedPbrTextures>`, and the frame is drawn by the public
`PlayerRuntime::render_offscreen_unified_hdr` path (hardware Apple M5 / Metal, 512×256,
off → on → off, twin never-attached control, fresh replay).

This takes the next step after the [Wave D route loader](../matsynth-trim-mip-tail-route-v1/README.md):
that loader was only called by a proof binary that built a proof-local
`UnifiedRenderFrameInput`. It is now reachable through the real `PlayerRuntime` frame-input
builder. It is still **explicit proof-level attach/select**: no scene node, asset/cook
producer, editor/catalog UI or windowed main-loop consumer exists. See
[Limitations and remaining production gap](#limitations-and-remaining-production-gap).

Authority: [closure board](../continuum-tessera-closure-board.md) · predecessor
[loader/route proof](../matsynth-trim-mip-tail-route-v1/README.md) · machine receipt:
[receipt.json](receipt.json) · artifact hashes: [manifest.json](manifest.json)

![runtime off: attached but disabled](capture-off.png)
![runtime on: cached trim material](capture-on.png)

`capture-off.png` is runtime A at tick 3 (set attached, selected, **disabled**); it equals the
never-attached twin at tick 3 byte-for-byte. `capture-on.png` is tick 6 after three consecutive
ON frames, showing the selected `trim_top_red_plaster_weathered` region on a 4 m × 1 m quad.

## What landed

### 1. Cached material attachment — `crates/foreplay-player/src/trim_mip_tail_materials.rs`

| Item | Contract |
|---|---|
| `TrimMipTailQuadPlacement { center: [f32; 3], width_m, height_m, yaw_radians }` | World-space opaque two-triangle quad: local XY, faces +Z, top-left UV `(0, 0)` at `+Y`, CCW `[0,1,2,0,2,3]`, white albedo, metallic 0, no shadows. `draw_item()` is four vertices + six indices + a translation/yaw `Mat4` — no texture work. |
| `TrimMipTailRuntimeAttachment::new(set, placement)` | Owns the loaded set. Starts **disabled** and with **no region selected**, so attaching is inert. |
| `select_region(id) -> bool` / `selected_region()` / `clear_region_selection()` | Selects one region from the set; returns `false` (leaving any prior selection) for an unknown id. |
| `frame_draw() -> Option<TrimMipTailRuntimeDraw>` | Per frame: if enabled and selected, clones the set's **same cached** `Arc<ImportedPbrTextures>` and calls `placement.draw_item()`. Increments `frames_considered` every call and `frames_emitted`/`material_arc_binds` only when it emits. It does **not** read files, hash artifacts, decode PNGs or rebuild `ImportedPbrTextures`. |
| `TrimMipTailRuntimeStats { frames_considered, frames_emitted, material_arc_binds }` | Per-attachment public counters used by the proof (`considered=6`, `emitted=3`, `binds=3` after the sequence). |
| `TrimMipTailRuntimeDraw { region_id, draw_item, material }` | The frame contribution the runtime consumes. |

The attachment lives in the loader module, so the new public types are reachable at
`foreplay_player::trim_mip_tail_materials::*` (the existing `pub mod`/re-exports were not
changed). Two loader-module unit tests were added: quad UV/winding/placement, and
disabled/unknown-region/selection/cached-Arc behaviour.

### 2. Runtime ownership and frame-input wiring — `crates/foreplay-player/src/runtime.rs`

* New field `PlayerRuntime.trim_mip_tail_materials: Option<TrimMipTailRuntimeAttachment>`,
  initialized `None`. Existing runtimes are unaffected until explicitly attached.
* Public API (additive):
  * `attach_trim_mip_tail_materials(TrimMipTailMaterialSet, TrimMipTailQuadPlacement)`
  * `detach_trim_mip_tail_materials() -> Option<TrimMipTailRuntimeAttachment>`
  * `trim_mip_tail_attachment[_mut]()`, `trim_mip_tail_materials()`
  * `select_trim_mip_tail_region(region_id) -> bool`, `clear_trim_mip_tail_region()`,
    `trim_mip_tail_region() -> Option<&str>`
  * `set_trim_mip_tail_materials_enabled(bool) -> bool` (returns `false` if unattached, or if
    enabling without a selected region), `trim_mip_tail_materials_enabled()`
  * `set_trim_mip_tail_placement(TrimMipTailQuadPlacement) -> bool`,
    `trim_mip_tail_runtime_stats() -> Option<TrimMipTailRuntimeStats>`
* `unified_scene_input` (the shared builder behind `render_offscreen_unified_hdr`,
  `profile_offscreen_unified` and `render_windowed_raster`) now ends with:

  ```rust
  if let Some(trim) = self.trim_mip_tail_materials.as_mut() {
      if let Some(draw) = trim.frame_draw() {
          // keep draw_item_extras / imported_pbr_textures parallel to draw_items
          ...
          input.draw_items.push(draw.draw_item);
          input.draw_item_extras.push(UnifiedDrawExtras::default());
          input.imported_pbr_textures.push(Some(draw.material));
      }
  }
  ```

  Before appending, both parallel lists are padded with their existing "no extras"/"no imported
  maps" values (`UnifiedDrawExtras::default()`, `None`) up to `draw_items.len()`, so the new
  quad's cached material lands at its own unmodified draw index. When nothing is attached, or
  the attachment is disabled/unselected, the builder emits exactly the previous frame.

Minimal public API use:

```rust
let set = TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))?;
runtime.attach_trim_mip_tail_materials(
    set,
    TrimMipTailQuadPlacement { center: [0.0, 0.0, 0.0], width_m: 4.0, height_m: 1.0, yaw_radians: 0.0 },
);
runtime.select_trim_mip_tail_region("trim_top_red_plaster_weathered");
runtime.set_trim_mip_tail_materials_enabled(true);
let frame = runtime.render_offscreen_unified_hdr(512, 256)?;
```

One runtime unit test was added: `trim_mip_tail_attachment_appends_cached_material_quad_to_unified_scene_input`
(no GPU draw required). It asserts the baseline draw count, inert attach, rejected
enable-before-select / unknown region, three consecutive inputs with `draw_items.len() ==
baseline + 1`, `draw_item_extras.len() == imported_pbr_textures.len() == draw_items.len()`, the
last texture slot pointing at the **same Arc** (pointer equality), unchanged loader verification
counters, then disable → baseline draw count, and detach.

### 3. Proof binary — `crates/foreplay-player/src/bin/matsynth_trim_mip_tail_runtime_proof.rs`

It drives only the public production runtime path on a normal `IrScene` (backdrop +
`DirectionalLight3D` + `Camera3D`; no trim-specific scene node):

```text
TrimMipTailMaterialSet::load(manifest, Some(spec))                   // once, main sequence
 2 × PlayerRuntime::step_frame + render_offscreen_unified_hdr        // off warm-up
PlayerRuntime::attach_trim_mip_tail_materials(set, placement)        // disabled, unselected
PlayerRuntime::select_trim_mip_tail_region(region)
 1 × render_offscreen_unified_hdr                                    // attached, still disabled
PlayerRuntime::set_trim_mip_tail_materials_enabled(true)
 3 × (step_frame(1/60) -> render_offscreen_unified_hdr(512, 256))    // trim on frames
PlayerRuntime::set_trim_mip_tail_materials_enabled(false)
 2 × render_offscreen_unified_hdr                                    // off again
```

`placement` is 4.0 m × 1.0 m at the origin, preserving the selected region's spec physical-rect
aspect (2.0 m × 0.5 m). The draw is `PlayerRuntime`'s regular builder:
`unified_scene_input` → `TrimMipTailRuntimeAttachment::frame_draw` → cached Arc at the quad's
`imported_pbr_textures` index → cached `UnifiedSceneRenderer` (whose imported-material cache is
pointer-keyed by `Arc::as_ptr`).

The binary also runs a **twin never-attached control runtime** with the same scene, step count
and ticks (so SSGI/SSR temporal history and frame indices line up), records per-frame pooled
`GpuAllocMetrics` deltas, runtime trim stats, Arc pointer and `Arc::strong_count`, and performs
a **fresh runtime + fresh loader call replay** that must match every frame's HDR and RGBA8
hash. Captures, `receipt.json` (all 12 checks + per-frame hashes) and `manifest.json`
(artifact hashes) are written to `--out`.

## Measured result (this run, 512×256, hardware)

| item | value |
|---|---|
| adapter | `Apple M5 (Metal) - Driver:  [IntegratedGpu]`, `is_hardware_accelerated == true` |
| scene | backdrop slab 7.0 × 4.5 × 0.05 (rgb 0.18/0.20/0.24, roughness 0.75, no shadow) + directional key `[0.58,-0.48,-0.66]` rgb `[1.0,0.95,0.85]` energy 3.4 + `Camera3D` `[0,0,5.2]` → `[0,0,0]`, fov 30° |
| pipeline | `PlayerRuntime` default `UnifiedPipelineConfig` (SSGI/SSR/SSS/fog/decals on; default ray config off) |
| contract | 12 regions · 84 levels · 336 artifacts · 32,290,254 B; `sampling_scope = region_isolated`, `atlas_gutter_required_px = 0`; `files_checked = 336`, `dimension_checks = 336`, `total_bytes = 32,290,254` |
| manifest SHA-256 | `f5c169b5030337f25036ab73385a808340c5705a02b8188c16d011f68c21748e` (94,431 B) |
| fixture spec SHA-256 | `77ec8fbd40e9240228b3eee8e20fd36c440103798237c7a2a0c233020123fc6c` |
| selected region | `trim_top_red_plaster_weathered`, 1536×384 level 0, 7 levels `1536×384 … 24×6`, wrap U Repeat / V ClampToEdge; placement 4 m × 1 m |
| loader calls | **1** in the main sequence (+ 1 for the fresh replay); `per_frame_loader_or_hash_calls = 0` by construction, confirmed by unchanged verification counters and Arc pointer after every frame |
| loader load wall time | 13,325.7 ms main; 12,003.9 ms replay (debug-profile process, includes 336 SHA-256 re-reads + PNG decode + `ImportedImage` build; no performance claim) |
| cached `Arc` pointer | `0x10482efd0` before attach and after all 8 frames (unchanged) |
| `Arc::strong_count` | attached_disabled = **1** (set only); on_1 / on_2 / on_3 = **2 / 2 / 2** (set + renderer imported-material cache); after disable = **1** (current-frame prepared cache drops the entry) |
| on-frame stats | `frames_considered` 2/3/4 and `frames_emitted` 1/2/3, `material_arc_binds` 1/2/3; final considered/emitted/binds = 6/3/3 |
| on-frame geometry | `draw_calls` 1 → **2**, `triangles` 12 → **14** (exactly +1 draw / +2 triangles vs same-tick control) |
| determinism | fresh runtime + fresh loader call: all **8** frames' HDR and RGBA8 hashes identical |
| checks | **12 passed, 0 failed** (`receipt.json` `status: "pass"`) |

### Frames and captures

| Label | Tick | Draws / tris | HDR SHA-256 | RGBA8 SHA-256 |
|---|---:|---:|---|---|
| off_warmup_1 | 1 | 1 / 12 | `7d83801f833d81b25f4bd07e6354059af182b51acc22650a3f8fff61cb970822` | `f0a3b97b4fde061889d55cfefced195aec9ccbaad4913a5359fad41ce3ddc32a` |
| off_warmup_2 | 2 | 1 / 12 | `d1c8160560c8c54e5d07a23b0c6b246586c41e3cc4717579ff1752ccd99438ca` | `ed5f76bed44ee9821b5175286d80d87553e49f18f0f9c50a46baac396c2704e8` |
| **attached_disabled** (`capture-off.png`) | 3 | 1 / 12 | `abaff74193795b6c5274e98621ac1a5ec672ab05cfb337b1bb5f576adcf1ce48` | `fc59b27597da21a54ad17ff438b647beacaf28c529ab7efbe06587e5675f1e19` |
| on_1 | 4 | 2 / 14 | `4c7966122430ace800c7a61a14c113503586e371d03829dc5da9224cf05ce742` | `54f10815e1b0d9cd55c26720d418dde36cc9a054736f063c4760a07a00bc681b` |
| on_2 | 5 | 2 / 14 | `4b536cac1d136d2c3f8de95517b472bfe4f253cbf119beedcdaccf5d9021a7bf` | `9f7bd24fea7119114c1af312ab02258154f64e3f0a91850b1f90c46c4fd55267` |
| **on_3** (`capture-on.png`) | 6 | 2 / 14 | `66bf54c8f89651a70e6234ac687d964190f4272310075630e1573143f035c79a` | `484b7377822171a652d9de2f68d5948826ecab083fcfd0529832e16249145d17` |
| off_after_1 (`capture-off-after.png`) | 7 | 1 / 12 | `3c9f6130f34a64082d7fbec8d1d1bb1bd6fee51ab3d076251cb419e22cc2db34` | `535675d5070112a6625440512e46cdd65e59a266d2ac2e41622936e9e0d37776` |
| off_after_2 | 8 | 1 / 12 | `cd98d5835866cea8df90f70d12947a193aff61d20dbc862d53ae0f5cdab882ac` | `c50490b1fe99aa9223a629b1130b4ec7c7ea72d7aaede025290de08193adb00e` |

`off_warmup_1/2`, `attached_disabled` and both `off_after` frames are **byte-identical**
(HDR + RGBA8) to the never-attached control runtime at the same ticks
(`off_before_frames_match_never_attached_control`,
`attached_disabled_frame_matches_control`, `off_after_disable_matches_control`).
`on_1..3` differ from the same-tick control. Per-frame HDR hashes differ between ticks because
the runtime's default pipeline has SSGI/SSR history — hence the aligned twin control rather than
comparing different ticks.

### Off → on pixel delta (final on tick, versus aligned control)

| Measure | Value |
|---|---:|
| changed pixels (`any channel |ΔHDR| > 1e-5`) | **95,408 / 131,072 = 72.79 %** |
| mean abs channel delta | 0.016098 |
| max abs channel delta | 0.134632 |
| peak channel, control / on | 1.0 / 1.0 |
| per-on-frame changed pixels | 95,023 (72.50 %), 95,448 (72.82 %), 95,408 (72.79 %) |

[capture-on-minus-off.png](capture-on-minus-off.png) is the sqrt-tonemapped
`abs(HDR(on) − HDR(control))` for the final on tick (the quad region, seen through the runtime's
own default pipeline). [capture-off-control-on-tick.png](capture-off-control-on-tick.png) is the
control RGB of that tick.

### Pooled GPU allocation deltas (renderer `GpuAllocMetrics`)

| Frame | new buffers | new textures | new bind groups | buffer bytes allocated |
|---|---:|---:|---:|---:|
| off_warmup_1 (cold) | 47 | 9 | 15 | 59,043,024 |
| off_warmup_2 | 0 | 0 | 0 | 0 |
| attached_disabled | 0 | 0 | 0 | 0 |
| on_1 | 3 | 0 | 1 | 4,640 |
| on_2 | 0 | 0 | 0 | 0 |
| on_3 | 0 | 0 | 0 | 0 |
| off_after_1 | 0 | 0 | 0 | 0 |
| off_after_2 | 0 | 0 | 0 | 0 |

After the first on frame, every remaining frame reuses all pooled resources (deltas 0; reuses
are recorded in `receipt.json`). Totals after all frames: 50 buffers, 9 textures, 16 bind
groups, 59,047,664 buffer bytes; 326 buffer / 63 texture / 104 bind-group reuses.
Harness wall times around `render_offscreen_unified_hdr` (includes pixel readback): first cold
frame 2115 ms, on frames 255/262/189 ms, off-after 134/234 ms. No performance claim.

**Scope of these counters (important).** `GpuAllocMetrics` counts only the unified renderer's
*pooled* textures/buffers/bind groups. The imported-material textures and bind group are created
through `device.create_*` in `ImportedMaterialLayout::material` and are **not** counted. So the
zero pooled deltas after on_1 are not an "imported uploads = 0" instrumented counter. Reuse on
consecutive on frames is established by the stable `Arc` pointer (`0x10482efd0`), `strong_count
2` steady on on_1–on_3 (the renderer's `ImportedMaterialCache` retains the same allocation) and
`ImportedMaterialCache::prepare`'s pointer-keyed lookup, which only uploads on a cache miss.
After disabling, strong_count falls back to 1: the renderer prepares the cache from the
current frame's referenced materials, so a later re-enable may recreate the bind group (no file
read/hash/decode; re-enable was not measured here).

### Checks in `receipt.json` (12/12 pass)

`hardware_adapter` · `loader_contract_and_hash_stats` ·
`attachment_starts_disabled_and_unselected` ·
`off_before_frames_match_never_attached_control` ·
`attached_disabled_frame_matches_control` ·
`trim_frames_emit_one_cached_material_quad_each` ·
`cached_arc_strong_count_steady_across_on_frames` ·
`loader_stats_unchanged_after_runtime_frames` ·
`on_frames_change_pixels_vs_aligned_never_attached_control` ·
`off_after_disable_matches_control` · `steady_frames_zero_pooled_gpu_allocations` ·
`deterministic_replay_fresh_runtime_fresh_set`

## Commands and tests (run 2026-12-21, isolated target)

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-runtime-target \
  cargo check -p foreplay-player --lib --locked
CARGO_TARGET_DIR=/tmp/foreplay-trim-runtime-target \
  cargo check -p foreplay-player --bin matsynth_trim_mip_tail_runtime_proof --locked
CARGO_TARGET_DIR=/tmp/foreplay-trim-runtime-target \
  cargo test -p foreplay-player --lib trim_mip_tail --locked
CARGO_TARGET_DIR=/tmp/foreplay-trim-runtime-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail_runtime_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --manifest docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json \
  --out docs/design/matsynth-trim-mip-tail-runtime-proof-v1
```

* `cargo test -p foreplay-player --lib trim_mip_tail` — **6 passed, 0 failed**
  (469 filtered out; 21.36 s):
  * `trim_mip_tail_materials::tests::quad_placement_builds_top_left_uv_two_triangle_quad`
  * `trim_mip_tail_materials::tests::attachment_is_disabled_and_region_selection_is_checked`
  * the 3 existing loader tests (`sha256_hex_matches_known_vector`,
    `loader_rejects_artifact_digest_mismatch`,
    `committed_contract_loads_into_cached_materials_for_all_regions`)
  * `runtime::tests::trim_mip_tail_attachment_appends_cached_material_quad_to_unified_scene_input`
* Proof capture exit 0, stdout summary: `status: PASS (12/12 checks); loader 12 regions / 336
  files verified / 32290254 bytes / 84 levels; selected 'trim_top_red_plaster_weathered' (4x1 m
  quad); frames: 8 main, 8 control; replay deterministic: true; off-after matches control: true`.
* Note: during the run the shared workspace had transient unrelated compile breakage in
  `foreplay-terrain` and `super-persona` from other agents; those were fixed by their owners
  and are not part of this change. The test/capture above are from the fixed tree.

## Artifacts

| File | Content |
|---|---|
| [README.md](README.md) | this document |
| [receipt.json](receipt.json) | status, 12 checks, loader verification/validation/hash stats, per-frame hashes + trim stats + allocation deltas, control frames, pixel diffs, replay; 40,274 B, sha256 `a2922c1c9d11977935ca7658e4effc18a913a6223e20e15a1c4142f994ebf376` |
| [manifest.json](manifest.json) | receipt hash, artifact hashes, loader/selected-region summary, totals |
| [capture-off.png](capture-off.png) | runtime A tick 3 — set attached, selected, disabled — 512×256, 188,459 B |
| [capture-on.png](capture-on.png) | runtime A tick 6 — third consecutive on frame — 512×256, 225,215 B |
| [capture-off-after.png](capture-off-after.png) | runtime A tick 7 — after disabling — 512×256 |
| [capture-off-control-on-tick.png](capture-off-control-on-tick.png) | never-attached twin control at tick 6 |
| [capture-on-minus-off.png](capture-on-minus-off.png) | sqrt-tonemapped abs(HDR(on) − HDR(control)) at tick 6 |

## Limitations and remaining production gap

* **Explicit proof-level runtime API only.** The caller loads the set, calls
  `attach_trim_mip_tail_materials`, selects a region and enables it. No scene/material asset
  reference, `foreplay-ir` recipe, cook/pack step, editor/asset-catalog entry or automatic
  loader exists; the windowed main loop has no trim scene node. This is not "trim is live in
  the game".
* **One quad, one selected region.** The runtime draws an opaque, unshadowed upright
  two-triangle quad for one region, not a general mesh/material binder: no alpha, shadow,
  anisotropy, mip bias, POM or per-node material asset. Other regions are loaded and cached but
  not drawn in this capture.
* **Eager, in-memory set.** All 12 regions (336 artifacts / 32,290,254 B / ~96 MiB RGBA8) are
  verified/decoded up front; ~13.3 s in this debug-profile run. No streaming, lazy load,
  eviction or persistence of the built images.
* **Imported-material reuse scope.** Stable cached `Arc` pointer + strong_count 2 across the
  three consecutive on frames; `GpuAllocMetrics` does not instrument imported-material
  `device.create_*` uploads. Disabling clears the renderer's current-frame-only imported cache
  entry (strong_count back to 1), so re-enabling can recreate the bind group — no file rehash
  or decode, but no persistent GPU handle. Re-enable was not measured.
* **Pipeline and scene.** `PlayerRuntime` default pipeline config at 512×256 on a proof scene
  with one backdrop, key light and `Camera3D`. Not a full game scene, GI/shadow/quality or
  performance claim. Harness wall times include readback; no GPU timestamp measurement.
* **Atlas and LOD.** The packed 12-region atlas gutter is still 0 px and untouched; only the
  contract's per-region isolated mip chains are consumed. No new mip generation. Sampler LOD is
  not instrumented (any width-minification figure is an estimate). TAA is off; SSGI/SSR history
  is why the twin same-tick control is used for the pixel delta.
