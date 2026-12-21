# MatSynth trim — 12-region per-region mip-tail engine proof v1

**Date:** 2026-12-21  
**State:** real Foreplay unified-renderer consumer capture on Apple M5 (Metal). G2 closure
evidence for the [closure board](../continuum-tessera-closure-board.md). Diagnostic proof, not
a quality ranking or performance claim. **No gutter repack.**

## What this closes

The validated [per-region mip-tail contract](../matsynth-trim-mip-tail-contract-v1/README.md)
(12 regions, 7 levels each, 84 levels, 336 PNGs, 32,290,254 B) previously had no consumer.
The older [engine mip proof](../matsynth-trim-engine-mip-proof-v1/README.md) consumed only
the two-region `matsynth-trim-mips-v1` demo. This proof reads the validated contract itself,
uploads its manifest-referenced levels, and captures **all 12 regions** with the real
unified renderer: mip tail off (level-0 maps only) vs on (the manifest's 7-level chain).

## Code

One new file only:
[matsynth_trim_mip_tail_engine_proof.rs](../../../crates/foreplay-player/src/bin/matsynth_trim_mip_tail_engine_proof.rs).
No shared IR/render/sampler edits and no `Cargo.toml` change.

Consumer steps per run:

1. Load the fixture `trim_sheet_spec.json` and parse the contract JSON into the
   `foreplay_ir::trim_mip_tail::TrimMipTailManifest` type; call
   `validate_against_spec(&TrimSheetSpec)`. The successful report is stored in `manifest.json`
   under `contract.validation_report`.
2. Re-read **every** manifest-referenced PNG (not only the selected regions) and compare
   byte length, SHA-256 and PNG dimensions with the manifest: `files_checked = 336`,
   `dimension_checks = 336`, `total_bytes = 32,290,254`, all mismatch counts 0.
3. For each selected region (default: all 12; `--region <id>` repeatable) read the
   **manifest `path` fields** relative to the manifest directory and decode them to RGBA8.
4. Upload the four maps through the production path:
   * off: `ImportedImage::new(...)` level-0 payloads only, no `with_mip_levels`;
   * on: level-0 base plus `ImportedImage::with_mip_levels(levels 1..=6)` for
     **albedo, normal_from_height, roughness and ao**;
   * both use `ImportedPbrTextures { albedo, normal, roughness, ambient_occlusion, uv_sampler }`
     where `uv_sampler` sets U from the spec `wrap_u` (Repeat) and V from `wrap_v`
     (ClampToEdge), W ClampToEdge, Linear min/mag and Linear mipmap filtering.
5. Render with `UnifiedSceneRenderer::render_frame` at `--render-width 192` (default):
   same quad, camera, directional light, shader and `proof_config()` for both sides; the only
   difference is whether `with_mip_levels` was called.
6. A third capture per region re-renders the on-material **without** its AO map to isolate the
   AO contribution at the same minified size.

### Channel packing

Level PNGs are decoded from the manifest paths; no filtering is redone in the consumer.

| Map | PNG source | RGBA8 upload |
|---|---|---|
| albedo | RGB8 sRGB | RGB + alpha 255 (`Rgba8UnormSrgb`, as before) |
| normal_from_height | RGB8 | RGB + alpha 255 (`Rgba8Unorm`) |
| roughness | luma | `[0, v, 255, 255]` — roughness in G, clean metalness B (draw metallic = 0) |
| ao | luma | `[v, v, v, 255]` — shader samples `.r`; attenuates indirect lighting only |

## Capture command

```sh
CARGO_TARGET_DIR=/tmp/foreplay-mip-tail-consumer-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail_engine_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --manifest docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json \
  --out docs/design/matsynth-trim-mip-tail-engine-proof-v1 \
  --render-width 192
```

An explicit subset is the same command plus repeated
`--region trim_top_red_plaster_weathered --region trim_bottom_cobblestone_01` flags. Subset
runs still validate the whole manifest and re-hash all 336 artifacts; they render/write only
the named regions.

## Measured result

* **Contract validated:** 12 regions · 84 levels · 336 artifacts · 32,290,254 bytes.
  `sampling.scope = "region_isolated"`, `separate_texture_per_region = true`,
  `cross_region_gutter_proof_required = false`, `atlas_gutter_required_px = 0`.
* **File verification:** 336 files checked, 336 dimension checks, 0 SHA-256 / byte-length /
  dimension mismatches.
* **Rendered:** 12 / 12 regions at 192 px wide (36 hardware frames: off, on, on-without-AO),
  adapter `Apple M5 (Metal)`. 423,936 rendered pixels.
* **Mip tail off → on:** 354,088 / 423,936 pixels changed (**83.52%**), 95,324 pixels changed
  with max channel |Δ| ≥ 8, mean of per-region mean abs RGB Δ **5.15 / 255**.
  Per-region changed-pixel share spans 64.6% (`trim_top_white_stucco`) to 88.6%
  (`trim_bottom_cliff_side`); largest mean abs Δ is 14.24 (`trim_bottom_cliff_side`).
* **Uploaded levels:** off = 48 single-level images (12 regions × 4 maps); on = 336 image
  levels (12 × 4 × 7) — i.e. 288 extra mip levels from the manifest, all four channels.
* **AO isolation:** removing the AO map from the minified on-material changes 160,691 / 423,936
  pixels (37.9%, weighted mean abs RGB Δ 0.33/255). The two top (1536×384) regions show 0
  changed pixels: their filtered AO is nearly white (level-3 mean 253/255) and the ambient
  term is small, so the AO contribution is below 8-bit resolution there. The AO map is still
  uploaded with its full 7-level chain for all 12 regions.

| Region | Source px | Render px | L0 px/m | Render px/m | Est. LOD | Changed px | Changed % | Mean abs RGB Δ | Max Δ | AO changed px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trim_top_red_plaster_weathered` | 1536×384 | 192×48 | 768 | 96 | 3.00 | 6,774 | 73.5% | 0.93 | 26 | 0 |
| `trim_top_white_stucco` | 1536×384 | 192×48 | 768 | 96 | 3.00 | 5,957 | 64.6% | 0.57 | 14 | 0 |
| `trim_mid_medieval_blocks_05` | 768×384 | 192×96 | 768 | 192 | 2.00 | 15,404 | 83.6% | 5.80 | 150 | 5,398 |
| `trim_mid_large_sandstone_blocks` | 768×384 | 192×96 | 768 | 192 | 2.00 | 15,713 | 85.2% | 5.06 | 139 | 7,962 |
| `trim_mid_old_stone_wall` | 768×384 | 192×96 | 768 | 192 | 2.00 | 14,984 | 81.3% | 7.68 | 140 | 7,538 |
| `trim_mid_sandstone_blocks_04` | 768×384 | 192×96 | 768 | 192 | 2.00 | 15,261 | 82.8% | 2.72 | 21 | 4,674 |
| `trim_bottom_gravel_ground_01` | 512×768 | 192×288 | 768 | 288 | 1.42 | 44,780 | 81.0% | 1.88 | 88 | 3,533 |
| `trim_bottom_cobblestone_01` | 512×768 | 192×288 | 768 | 288 | 1.42 | 48,136 | 87.1% | 7.76 | 136 | 32,133 |
| `trim_bottom_rock_face` | 512×768 | 192×288 | 768 | 288 | 1.42 | 48,768 | 88.2% | 8.77 | 130 | 32,794 |
| `trim_bottom_cliff_side` | 512×768 | 192×288 | 768 | 288 | 1.42 | 49,001 | 88.6% | 14.24 | 170 | 40,070 |
| `trim_bottom_worn_cracked_plaster` | 512×768 | 192×288 | 768 | 288 | 1.42 | 41,563 | 75.2% | 1.23 | 42 | 493 |
| `trim_bottom_quarry_wall` | 512×768 | 192×288 | 768 | 288 | 1.42 | 47,747 | 86.3% | 5.19 | 139 | 26,096 |

The off→on changes prove the hardware trilinear sampler is using the uploaded per-region
chains: they are not a ground-truth image-quality measurement and no RMSE/reference/blind
preference was run. The visual comparison is in [index.html](index.html).

## Mip hierarchy (recorded per region)

`manifest.json → regions[].mip_hierarchy` records, for every level 0..=6: `level`, `width`,
`height`, `width_ppx_per_m`, `height_ppx_per_m`, `height_min_m`, `height_max_m`,
`artifact_bytes` and `artifact_sha256` for all four channels. All three region tiers have the
same authored density (768 px/m at level 0) and the same 7-level floor-halving hierarchy:

| Tier | Level dimensions 0 → 6 | Width px/m 0 → 6 |
|---|---|---|
| top (1536×384, ×2 regions) | 1536×384, 768×192, 384×96, 192×48, 96×24, 48×12, 24×6 | 768 → 12 |
| mid (768×384, ×4 regions) | 768×384, 384×192, 192×96, 96×48, 48×24, 24×12, 12×6 | 768 → 12 |
| bottom (512×768, ×6 regions) | 512×768, 256×384, 128×192, 64×96, 32×48, 16×24, 8×12 | 768 → 12 |

`ppx_per_m` per region also records the render density and the width-ratio estimate
`estimated_lod = log2(level0_width / render_width)`: 3.00 for top regions, 2.00 for mid,
1.42 for bottom. This is an estimate, **not** an instrumented sampler read: the hardware
trilinear sampler chooses its LOD from screen-space UV derivatives. Captures are 192 px wide,
so level 0 is minified 8× / 4× / 2.67× for top / mid / bottom.

## Artifacts

| File | Content |
|---|---|
| `manifest.json` | `foreplay.matsynth_trim_mip_tail_engine_proof` v1: adapter, contract validation report, file verification, render/sampler config, totals, per-region captures + metrics + mip hierarchy + artifact SHA-256 |
| `index.html` | visual proof index, summary table, per-region comparison and diff images |
| `mip_tail_engine_off_<region>.png` | engine capture, level-0 maps only (192×48 / 192×96 / 192×288) |
| `mip_tail_engine_on_<region>.png` | same capture with the manifest 7-level chain on all four maps |
| `mip_tail_engine_comparison_<region>.png` | left = off, right = on; 4 px white divider |
| `mip_tail_engine_diff_<region>.png` | off→on absolute max-channel diff, ×4 amplified (black = identical) |
| `README.md` | this document |

Every capture record includes `width`, `height`, `bytes` and `sha256` of the PNG artifact.
48 PNGs in total: 12 regions × (off, on, comparison, diff).

## Commands and tests

Capture (above), plus:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-mip-tail-consumer-target \
  cargo test -p foreplay-render --lib imported_image_mip --locked

CARGO_TARGET_DIR=/tmp/foreplay-mip-tail-consumer-target \
  cargo test -p foreplay-player --bin matsynth_trim_mip_tail_engine_proof --locked

CARGO_TARGET_DIR=/tmp/foreplay-mip-tail-consumer-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail --locked -- \
  validate --fixture docs/design/matsynth-trim-baseline-fixture \
  --manifest docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json
```

The proof binary's tests cover the changed-pixel/mean/max metric helpers and a consumer-side
test that validates the committed contract manifest against the fixture spec, re-hashes all
336 artifacts and decodes all 12 regions × 4 channels × 7 levels (336 level payloads) from the
manifest-referenced paths.

### Test results

* `cargo test -p foreplay-render --lib imported_image_mip` — **2 passed, 0 failed**
  (`imported_image_mip_chain_validates_level_dimensions`,
  `imported_image_mip_chain_rejects_wrong_payload_size`; 651 filtered out).
* `cargo test -p foreplay-player --bin matsynth_trim_mip_tail_engine_proof` — **3 passed,
  0 failed** (`sha256_hex_matches_known_vector`,
  `changed_pixel_metrics_count_rgb_differences_only`,
  `committed_contract_loads_all_12_regions_and_full_mip_hierarchy`; the last re-validates the
  contract + re-hashes and decodes all 336 committed PNG payloads in 9.43 s).
* `matsynth_trim_mip_tail validate ...` — exit 0:
  `valid: 12 regions, 84 levels, 336 artifacts, 32290254 bytes; scope=RegionIsolated;
  cross_region_gutter_proof_required=false; atlas_gutter_required_px=0`.

## Limitations (honest)

* One textured quad in the real unified renderer, not a full scene or mesh bake.
* **No gutter repack.** The packed 12-region atlas is unchanged and still has 0 px gutter; it
  is not safe for an atlas-resident mip sampler. This proof only consumes the per-region
  isolated chains declared by the contract (`separate_texture_per_region = true`).
* Sampler wrap comes from spec wrap bits (U Repeat, V ClampToEdge); no anisotropic filtering,
  mip bias, compressed textures, texture streaming, POM/parallax, GI probes or shadow-map
  claim. `proof_config()` keeps SSGI/SSR/SSS/volumetric fog/decals/TAA disabled.
* No quality ranking (no RMSE/reference/blind preference) and no performance claim. Frame
  timings are present in `manifest.json` but include cold pipeline setup.
* AO only attenuates indirect lighting in the shader. Under this low-ambient rig its 8-bit
  contribution is 0 pixels for the two top regions (filtered AO nearly white); the AO upload
  path is still exercised for all 12 regions and the other ten show a measurable delta.
* `estimated_lod` is a width-ratio estimate from `ppx_per_m`; no sampler-selected-LOD
  telemetry was captured. The sampler chooses (and may blend) levels itself.
* Only the contract's `max_mip_level` (6) chain is uploaded; no chain beyond mip 6. Height
  PNGs are not part of the contract and are not re-derived or validated here.
* Subset runs validate/re-hash the whole manifest but render/write only the selected regions.
