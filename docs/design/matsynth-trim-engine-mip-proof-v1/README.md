# MatSynth trim — real-engine mip-off vs mip-on proof v1

**Date:** 2026-12-21  
**State:** real Foreplay unified-renderer capture on Apple M5/Metal. Diagnostic proof, not a
quality ranking or performance claim.

## What changed in engine code

`ImportedImage` in
[imported_material.rs](../../../crates/foreplay-render/src/unified_pipeline/imported_material.rs)
now accepts full RGBA8 mip chains with `with_mip_levels(Vec<Vec<u8>>)`, validates every level's
dimensions, reports `mip_level_count()`, and uploads all levels to a mipmapped texture. The
imported-material sampler uses trilinear mip filtering when levels exist. Existing
single-level users are unchanged.

The capture also uses `ImportedPbrTextures.uv_sampler` from the region's wrap flags (U Repeat,
V ClampToEdge). Before this field existed, the shared imported sampler repeated both axes; the
counts below are from the wrap-aware recapture (they moved by 1–2 pixels).

Tests:
- `imported_image_mip_chain_validates_level_dimensions` — pass
- `imported_image_mip_chain_rejects_wrong_payload_size` — pass
- existing `unified_imported_pbr_changes_pixels_with_fixed_source_mesh` — pass
- existing `unified_imported_packed_roughness_and_metalness_are_independently_sampled` — pass

## Capture

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-builder-target \
  cargo run -p foreplay-player --bin matsynth_trim_engine_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --mips docs/design/matsynth-trim-mips-v1 --render-width 192 \
  --out docs/design/matsynth-trim-engine-mip-proof-v1
```

Per-region **height-aware** mip chains (albedo, normal-from-height, roughness) are uploaded
through `ImportedImage::with_mip_levels`. Both sides use the same geometry, camera, light and
shader; left is level-0 maps only, right is the same material with the 7-level mip chain. Render
width 192 forces minification so the hardware trilinear sampler selects a higher mip.

| Region | Render | Changed pixels (off→on) | Mean abs RGB Δ /255 |
|---|---:|---:|---:|
| `trim_mid_medieval_blocks_05` | 192×96 | 15,390 / 18,432 (83.5%) | 5.45 |
| `trim_bottom_cobblestone_01` | 192×288 | 48,166 / 55,296 (87.1%) | 7.69 |

The mip-on captures are visibly smoother in high-frequency brick/pebble detail, and the pixel
changes prove the hardware sampler is using the uploaded chain. This is **not** a ground-truth
image-quality measurement; no reference RMSE or blind preference was run.

## Limitations

- Per-region mip tails only. The packed 12-region atlas still has **zero gutter** and is not safe
  for cross-region bilinear sampling; this proof does not fix the packed atlas.
- No anisotropic filtering, compressed textures, POM, GI, shadows or streaming.
- Single textured quad, two regions. No performance claim (the single-frame timings include
  cold pipeline setup).
- Full files and SHA-256 hashes: `engine_proof_manifest.json`; visual index: `index.html`.
