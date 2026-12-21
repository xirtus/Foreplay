# MatSynth trim proof v1 — flat vs raking material vs parallax

**Date:** 2026-12-21  
**State:** CPU preview capture; **not** the Foreplay real-time renderer, not a GPU capture, and not an
AAA/external comparison claim.

Generated from the [12-region baseline fixture](../matsynth-trim-baseline-fixture/README.md) by
[matsynth_trim_proof.rs](../../../crates/foreplay-player/src/bin/matsynth_trim_proof.rs):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-trim-builder-target \
  cargo run -p foreplay-player --bin matsynth_trim_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-proof-v1
```

## What the three panels are

For each chosen region (`trim_mid_medieval_blocks_05`, `trim_bottom_cobblestone_01`):

1. **Flat** — the sRGB albedo atlas crop (control).
2. **Shaded** — GL tangent normal + local AO + roughness, lit by the fixed raking direction
   `(-0.579, 0.479, 0.659)` with a Blinn specular term and an ACES-like tone transform.
3. **Parallax** — the same shade at a shifted sample from a 24-layer CPU height ray-march,
   view vector `(-0.400, 0.340, 0.851)`, max UV shift 0.035.

`comparison_<region>.png` stitches the three at native crop resolution. `index.html` is the
labelled contact sheet. Raw maps and hashes are in `proof_manifest.json`.

## Measured output (CPU preview, not a quality claim)

| Region | Size | px/m | Height range | Normal vs height angle (median / p95) | Flat→shaded mean abs Δ | Shaded→parallax mean abs Δ |
|---|---:|---:|---:|---:|---:|---:|
| `trim_mid_medieval_blocks_05` | 768×384 | 768 | 0.02037 m | 0.178° / 0.292° | 17.71 | 24.89 |
| `trim_bottom_cobblestone_01` | 512×768 | 768 | 0.03510 m | 0.175° / 0.293° | 22.78 | 30.64 |

The normal-vs-height agreement is a sanity check (the stored normals come from the same
MatSynth height). The large flat→shaded change confirms the raking light reaches the surface
relief. **Do not call this proof “better” than another engine from these numbers.**

## Limitations

- CPU preview only: no GPU timestamps, no runtime, no engine material path.
- Level-0 maps only; no mip/gutter chain, UV unwrap/mesh bake, GI, shadow-map radiance,
  POM self-shadow, occlusion-correct parallax, or silhouette change.
- Parallax is a bounded preview ray-march, not a validated engine POM implementation.
- No comparison against Assassin's Creed, Unreal, Houdini or any other external reference.
