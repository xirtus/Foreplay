# MatSynth trim — real unified-renderer proof v1

**Date:** 2026-12-21  
**State:** real Foreplay unified-renderer capture on the local Apple M5/Metal device; **not** an AAA
comparison, not a POM/mip proof, and not a performance measurement.

[matsynth_trim_engine_proof.rs](../../../crates/foreplay-player/src/bin/matsynth_trim_engine_proof.rs)
uploads the authored albedo, tangent-normal and roughness maps through the production
`ImportedPbrTextures` path and draws one world-space quad with the unified HDR renderer. The two
frames use the same camera and directional light:

- **Left / `engine_flat_*`** — albedo-only imported material
- **Right / `engine_full_*`** — albedo + tangent normal + roughness

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-builder-target \
  cargo run -p foreplay-player --bin matsynth_trim_engine_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-engine-proof-v1
```

The command exited 0 and both captures report `used_hardware_gpu: true`.
Adapter: `Apple M5 (Metal) - Driver:  [IntegratedGpu]` (the drive string is the engine's summary, as
reported).

**Sampler correction (round 14):** the proof now sets the optional
`ImportedPbrTextures.uv_sampler` from the authored wrap flags — `wrap_u = true` → Repeat,
`wrap_v = false` → ClampToEdge — with linear/trilinear filtering. Before this field existed the
shared imported-material sampler was Repeat on both axes, so the earlier v1 capture did not obey
the spec at V borders. This recapture is the authoritative v1 result; its counts moved only
slightly (medieval blocks 450,080 → 450,113 changed pixels; mean Δ 6.39 → 6.40), while the
cobblestone row stayed effectively unchanged.

| Region | Source crop | Render | Physical quad | Changed pixels | Mean abs RGB Δ (0–255) |
|---|---:|---:|---:|---:|---:|
| `trim_mid_medieval_blocks_05` | 768×384 | 1024×512 | 1.0×0.5 m | 450,113 / 524,288 (85.8%) | 6.40 |
| `trim_bottom_cobblestone_01` | 512×768 | 1024×1536 | 0.667×1.0 m | 1,391,638 / 1,572,864 (88.5%) | 16.55 |

Light travel direction: `[0.58, -0.48, -0.66]`, color `[1, 0.95, 0.85]`, energy 3.4. Camera: 30° vertical
FOV, perspective, quad in XY, top-left UV (0,0). All artifact hashes are in
`engine_proof_manifest.json` and match files on disk.

The capture shows the real engine material path accepting the generated maps and the normal +
roughness maps changing real rendered pixels and producing visibly deeper relief than albedo-only.

## Limitations (important)

- Single textured quad; not a mesh bake, atlas UV assignment, full scene, or runtime feature.
- `ImportedPbrTextures` has no AO input in this path — the generated local AO map is **not** used here.
- No POM/parallax, mip/gutter chain, GI, shadow map, streaming, or performance claim. Frame
  `total_frame_ms` numbers include pipeline creation (first frame is cold), so do not compare them.
- No comparison to Assassin's Creed, Unreal, Houdini or any other external reference.

Files: `engine_flat_*`, `engine_full_*`, `engine_comparison_*`, `engine_proof_manifest.json`,
`index.html`.
