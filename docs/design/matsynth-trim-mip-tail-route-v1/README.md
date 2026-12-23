# MatSynth trim — mip-tail production route v1 (reusable loader/cache + one unified frame)

**Date:** 2026-12-21  
**Mode:** ENGINE R&D — Wave D **G2b** of the [closure board](../continuum-tessera-closure-board.md)  
**State:** reusable library loader/cache **plus** a route proof that uses it for one real
`UnifiedSceneRenderer::render_frame` (hardware GPU) capture of all 12 regions. It is **not**
wired into the live player main loop. No gutter repack, no new mip generation.

## What this closes (and what it does not)

The validated [per-region mip-tail contract](../matsynth-trim-mip-tail-contract-v1/README.md)
(12 regions · 7 levels · 84 levels · 336 PNGs · 32,290,254 B) was consumed only by
[matsynth_trim_mip_tail_engine_proof.rs](../../../crates/foreplay-player/src/bin/matsynth_trim_mip_tail_engine_proof.rs):
that proof binary had its own per-level decode/`with_mip_levels` code and rebuilt
`ImportedPbrTextures` for every upload.

This wave adds the **route**:

* a reusable library module `foreplay_player::trim_mip_tail_materials` whose
  `TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))` validates the contract, re-reads
  every manifest-referenced PNG (bytes / SHA-256 / dimensions), decodes the four maps with the
  established channel packing and hands back one cached `Arc<ImportedPbrTextures>` per region;
* a small route proof binary that contains **no per-level mip code of its own** — it calls the
  loader once and draws all 12 returned materials (12 separate quads, at the baseline atlas
  physical layout) in one real unified-renderer frame, three times, to show the persistent
  material set is reused.

**Not claimed:** the loader is not called by the live player/runtime loop or by a cook/pack
path yet; the packed 12-region atlas is still 0 px gutter; no quality or performance claim.
See [Limitations and remaining production gap](#limitations-and-remaining-production-gap).

## Code

| File | Change |
|---|---|
| [`crates/foreplay-player/src/trim_mip_tail_materials.rs`](../../../crates/foreplay-player/src/trim_mip_tail_materials.rs) | **new** library module: `TrimMipTailMaterialSet`, `TrimMipTailMaterial`, `TrimMipTailFileVerification`, `TrimMipTailMaterialError`, `verify_manifest_artifacts`, `sha256_hex`; 3 unit tests |
| [`crates/foreplay-player/src/bin/matsynth_trim_mip_tail_route.rs`](../../../crates/foreplay-player/src/bin/matsynth_trim_mip_tail_route.rs) | **new** route proof binary: loader → 12-quad unified frame → 3 repeated frames; 2 unit tests |
| [`crates/foreplay-player/src/lib.rs`](../../../crates/foreplay-player/src/lib.rs) | `pub mod trim_mip_tail_materials;` + re-exports of the public loader types |
| `docs/design/matsynth-trim-mip-tail-route-v1/` | this README, `manifest.json`, `mip_tail_route_frame.png` |

No `foreplay-ir` edit. No shared render/shader edit. No `Cargo.toml` change.

## Public API (reusable route)

```rust
use foreplay_player::trim_mip_tail_materials::TrimMipTailMaterialSet;

let set = TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))?; // validate + verify + build + cache
let albedo_or_whatever: std::sync::Arc<foreplay_render::ImportedPbrTextures> =
    set.material("trim_top_red_plaster_weathered").unwrap();
// same Arc on every call -> pass it straight into UnifiedRenderFrameInput::imported_pbr_textures
```

| Item | Contract |
|---|---|
| `TrimMipTailMaterialSet::load(manifest_path, spec: Option<&TrimSheetSpec>)` | Parse `mip_tail_manifest.json`; `validate_structure()`; with `Some(spec)` also `validate_against_spec(spec)`; verify every referenced file; decode + build a material for every region |
| `TrimMipTailMaterialSet::load_against_spec(manifest, manifest_dir, spec)` | Same from an already-parsed manifest with spec binding |
| `TrimMipTailMaterialSet::from_manifest(manifest, manifest_dir)` | Structure validation only (`validate_structure`) |
| `manifest()`, `manifest_dir()`, `verification()`, `validation_report()` | Loaded contract, artifact root, `TrimMipTailFileVerification { files_checked, dimension_checks, total_bytes }`, optional spec-bound `TrimMipTailValidationReport` |
| `regions()`, `region(id)`, `material(id)` | `&[TrimMipTailMaterial]` in manifest order, one descriptor, or a clone of the **same cached** `Arc<ImportedPbrTextures>` |
| `TrimMipTailMaterial` | `region_id`, `wrap_u`, `wrap_v`, `width`, `height` (level 0), `mip_level_count`, `level_dimensions: Vec<(u32,u32)>`, `material: Arc<ImportedPbrTextures>` |
| `verify_manifest_artifacts(&manifest, dir)` | Verify-only helper: byte length + SHA-256 + PNG dimensions for every manifest artifact, no decoding |
| `sha256_hex(bytes)` | lowercase SHA-256 hex helper used by the loader and the route receipt |

`TrimMipTailMaterialError` distinguishes read failures, manifest parse failures, contract
validation errors (`TrimMipTailError`) and per-artifact failures (byte length, SHA-256, PNG
header/decode dimension, `ImportedImage` rejection); it fails closed on the first mismatch.

### What the loader does per region / level

1. `TrimMipTailManifest` is the `foreplay_ir::trim_mip_tail` type and stays the authority:
   `validate_structure()` + `validate_against_spec(&TrimSheetSpec)` (the latter when a spec is
   supplied).
2. Every one of the 336 referenced artifacts is read from its manifest `path` (relative to the
   manifest directory) and compared with the contract: byte length, SHA-256, and PNG dimensions
   against `level.width × level.height`. Counts are returned in
   `TrimMipTailFileVerification`.
3. The PNG is decoded to tightly packed RGBA8 with the same channel packing as the engine proof:
   albedo / normal_from_height RGB8 + alpha 255; roughness luma in G, 255 in B (draw metallic
   factor is 0); AO luma replicated in R (shader samples `.r`).
4. `ImportedImage::new(level 0)` + `ImportedImage::with_mip_levels(levels 1..=max_mip_level)`
   builds all four maps; `ImportedPbrTextures.uv_sampler` comes from the contract's wrap bits
   (U Repeat iff `wrap_u`, V Repeat iff `wrap_v`, W ClampToEdge, Linear mag/min, Linear mipmap).
5. The material set holds the `Arc<ImportedPbrTextures>` for every region. `material(id)` returns
   a clone of that same allocation, **never a rebuild**.

### Why the cached `Arc` is the persistent material path

`unified_pipeline/imported_material.rs` (`ImportedMaterialCache::prepare`) keys its bind-group
cache by `Arc::as_ptr(&ImportedPbrTextures) as usize` and calls `ImportedMaterialLayout::material`
(which does the texture/bind-group uploads) **only on a cache miss**. A caller that holds a
`TrimMipTailMaterialSet` and keeps passing its `Arc`s therefore reuses the uploaded textures and
bind group on later frames. Rebuilding the set/material per frame would defeat that, which is
exactly what the old proof binary did.

## Route proof CLI

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-route-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail_route --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --manifest docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json \
  --out docs/design/matsynth-trim-mip-tail-route-v1 --render-width 1024
```

The binary reads the fixture spec, calls `TrimMipTailMaterialSet::load(&manifest, Some(&spec))`
once, then builds **one** `UnifiedRenderFrameInput` with 12 draw items — one quad per manifest
region, placed from the spec's `physical_rect` at the 4 m × 2 m baseline atlas layout — and the
12 cached `Arc<ImportedPbrTextures>` in `imported_pbr_textures` (index-aligned with the draws).
The frame is then rendered three times with the same input (frame 1 cold, frames 2–3 repeated).

`proof_config()` is the same diagnostic rig as the earlier engine proof (SSGI/SSR/SSS/volumetric
fog/decals/TAA off; minimal ambient + box-room PMREM; 512 shadow map; directional light
`[0.58, -0.48, -0.66]`, `[1.0, 0.95, 0.85]`, energy 3.4; clear colour black). Camera is a 30°
perspective looking down −Z from `z = 3.956 m` with a 1.06 margin.

### Measured result (hardware: `Apple M5 (Metal) - Driver: [IntegratedGpu]`)

* **Contract validated:** 12 regions · 84 levels · 336 artifacts · 32,290,254 bytes;
  `sampling_scope = region_isolated`, `cross_region_gutter_proof_required = false`,
  `atlas_gutter_required_px = 0`. Manifest SHA-256
  `f5c169b5030337f25036ab73385a808340c5705a02b8188c16d011f68c21748e`.
* **Loader file verification:** `files_checked = 336`, `dimension_checks = 336`,
  `total_bytes = 32,290,254`; any byte/length/SHA-256/dimension mismatch fails the load.
* **Loader output:** 12 region materials · 4 maps per region · 7 levels per map
  (`with_mip_levels` chain present on all four maps) · per-region `uv_sampler` from wrap bits ·
  12 cached `Arc`s (all 12 `Arc::ptr_eq` to what the draw list holds, also after the frames).
* **Frame:** 1024×512 RGBA8, 12 separate quads at the spec physical layout, **3× minification**
  (source level 0 = 768 px/m; 1024 px / 4 m = 256 px/m). 467,497 of 524,288 pixels non-black
  (clear colour is black); mean RGB 155.42/255. All three frames produce the same RGBA8:
  `141991d4b003351ee81deca9987e5020b63ce4b03f9d75e8a5cec11e04cb8673`.
  PNG: 1024×512, 807,011 bytes, SHA-256
  `63a749b0917371bdaa3ec1eeed1cc3e10528d055e239364bfc941316841f1240`.
* **Persistent material set across 3 frames:** after all frames
  `set.material(id)` still returns the exact same `Arc` as the draw list for 12/12 regions.
  `Arc::strong_count` is 3 for all 12 before rendering (set field, retained draw-list copy,
  frame input) and 4 after the frames for all 12 — the extra reference is consistent with the
  renderer's `ImportedMaterialCache` entry retaining the same allocation.
* **Renderer pooled GPU allocation deltas** (`UnifiedSceneRenderer::gpu_alloc_metrics()`):

  | Frame | textures created | bind groups created | buffers created | reuses (texture / bind group / buffer) |
  |---|---:|---:|---:|---|
  | 1 (cold) | 9 | 12 | 35 | 0 / 0 / 0 |
  | 2 | **0** | **0** | **0** | 9 / 12 / 35 |
  | 3 | **0** | **0** | **0** | 9 / 12 / 35 |

  Frame 1 allocated 149,921,344 buffer bytes; frames 2–3 allocated 0. Frame wall times (diagnostic,
  cold pipeline setup included): 3245.76 / 407.32 / 307.29 ms. No performance claim.

  **Scope of those counters (important).** `GpuAllocMetrics` instruments the renderer's *pooled*
  textures/buffers/bind groups. The imported-material bind group and its textures are created
  via `device.create_*` inside `ImportedMaterialLayout::material` and are **not** counted by it.
  So the table shows the renderer reaches pooled steady state on frame 2; it is *not* an
  imported-material upload count. Material-cache reuse is established by the stable `Arc`
  identity (above) plus `ImportedMaterialCache::prepare`'s pointer-keyed lookup, which only
  uploads on a miss.

### Region placements in the one frame

| Region | Source level 0 | Approx. draw px (1024 wide) | Minification | Wrap (U / V) |
|---|---:|---:|---:|---|
| `trim_top_red_plaster_weathered` | 1536×384 | 512×128 | 3.0× | Repeat / ClampToEdge |
| `trim_top_white_stucco` | 1536×384 | 512×128 | 3.0× | Repeat / ClampToEdge |
| `trim_mid_medieval_blocks_05` | 768×384 | 256×128 | 3.0× | Repeat / ClampToEdge |
| `trim_mid_large_sandstone_blocks` | 768×384 | 256×128 | 3.0× | Repeat / ClampToEdge |
| `trim_mid_old_stone_wall` | 768×384 | 256×128 | 3.0× | Repeat / ClampToEdge |
| `trim_mid_sandstone_blocks_04` | 768×384 | 256×128 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_gravel_ground_01` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_cobblestone_01` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_rock_face` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_cliff_side` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_worn_cracked_plaster` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |
| `trim_bottom_quarry_wall` | 512×768 | 170.67×256 | 3.0× | Repeat / ClampToEdge |

The frame is a contact sheet: all 12 regions use their own per-region textures (no atlas texture,
no cross-region sampling). `width_minification` is a width-ratio estimate, **not** an
instrumented sampler read; the hardware trilinear sampler picks the LOD from screen-space
derivatives.

## Artifacts

| File | Content |
|---|---|
| `README.md` | this document |
| `manifest.json` | `foreplay.matsynth_trim_mip_tail_route` v1: loader/API identity, contract validation report, file verification, 12 placements, per-frame GPU deltas + RGBA8 hashes, pooled metrics, artifacts, limitations |
| `mip_tail_route_frame.png` | frame 1 capture, 1024×512 (12 regions, 12 cached materials) |

## Commands and tests

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-route-target \
  cargo test -p foreplay-player --lib trim_mip_tail_materials --locked
CARGO_TARGET_DIR=/tmp/foreplay-trim-route-target \
  cargo test -p foreplay-player --bin matsynth_trim_mip_tail_route --locked
```

### Test results (run 2026-12-21)

* `cargo test -p foreplay-player --lib trim_mip_tail_materials` — **3 passed, 0 failed**
  (467 filtered out; 16.82 s):
  * `trim_mip_tail_materials::tests::sha256_hex_matches_known_vector`
  * `trim_mip_tail_materials::tests::loader_rejects_artifact_digest_mismatch` — a
    structure-valid manifest with a tampered artifact SHA-256 fails closed naming the file.
  * `trim_mip_tail_materials::tests::committed_contract_loads_into_cached_materials_for_all_regions`
    — loads the committed manifest through the public API with the fixture spec; asserts
    12 regions, 336 files, 336 dimension checks, 32,290,254 bytes, the spec-bound validation
    report, level dimensions vs manifest for every region, `mip_level_count() == 7` on all four
    maps, `uv_sampler` present, wrap bits, and `Arc::ptr_eq` on repeated `material(id)`.
* `cargo test -p foreplay-player --bin matsynth_trim_mip_tail_route` — **2 passed, 0 failed**
  (`nonblack_pixels_ignores_alpha_only_differences`; `sheet_camera_frames_the_full_physical_sheet`).
* Route capture (command above) — exit 0:
  `loaded 12 regions / 336 artifacts verified; drew 12 quads in 3 frame(s) at 1024x512; steady-state zero pooled allocations: true; identical frames: true`.

## Limitations and remaining production gap

* **Not in the live renderer path yet.** The loader is a reusable `foreplay-player` library
  module and the only caller is the new route proof binary. No player main-loop / `runtime.rs`
  consumer, no asset pack / cook step writes or reads a persistent material handle, and no
  editor/asset-catalog entry. Closing that needs a real runtime owner to hold a
  `TrimMipTailMaterialSet` (or the equivalent per-region `Arc<ImportedPbrTextures>`) and index
  its `imported_pbr_textures` from a scene/material asset. Wiring that path is not part of this
  wave.
* **Eager, in-memory set.** The loader decodes all 12 regions up front into roughly 96 MiB of
  RGBA8 (plus PNG bytes read once). There is no lazy per-region load, streaming, eviction or
  persistence of the built images. A production cache would likely add an on-demand `region(id)`
  load and keep the same `Arc` identity rule.
* **Atlas gutter unchanged.** The packed 3072×1536 atlas is still 0 px gutter and still unsafe
  for an atlas-resident mip sampler. This route only consumes the contract's per-region isolated
  chains (`separate_texture_per_region = true`).
* **One diagnostic frame.** 12 quads at the baseline atlas physical layout, proof lighting rig
  with SSGI/SSR/SSS/fog/decals/TAA disabled; not a full scene, mesh bake, shadow or GI claim.
  No anisotropic filtering, mip bias, texture compression, streaming, POM/parallax, quality
  ranking (no RMSE/reference/blind preference) or performance claim.
* **Counters are pooled only.** As explained above, `GpuAllocMetrics` does not instrument the
  imported-material path; the material-cache reuse claim rests on the stable `Arc` identity and
  the pointer-keyed `ImportedMaterialCache::prepare`, not on a counter directly showing "0
  imported uploads on frame 2". Likewise `Arc::strong_count` going 3 → 4 is consistent with (not
  a substitute for) the renderer cache holding its entry; it cannot by itself attribute the
  extra reference.
* **Estimated LOD.** `width_minification = 3.0` is a source-width / draw-width ratio, not an
  instrumented sampler LOD read.
