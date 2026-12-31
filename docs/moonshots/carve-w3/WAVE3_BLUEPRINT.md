# `#1053` Wave 3 — `MEGAWAVE` + `MOONSHOT` Blueprint (`carve_live`)

## 1. `/maxvalue` EV Selection
- **`#1053` Wave 3 (`carve_live`):** `User_Impact=5`, `Ecosystem_Unlock=5` (wires `foreplay_flora` `SPRUCE`/`FIR`, `foreplay_core::omm_impostor`, `matsynth::snow::SNOW_WGSL`, and `PixSoma-Cine v2` HDR contract), `Ship_Probability=5`, `Critical_Path_Cost=2` → **`EV = 62.5`**.
- `#1057` was claimed concurrently by `eris-city-d6-1057`; `#1053` is completely free and collision-free.

## 2. Physics-Floor Baseline (`Wave 2`, `0a870600e`, Apple M5 Metal, `1920×1080`)
- Bandwidth floor (`8.29 MB` RGBA8 out @ `120–150 GB/s`): **`0.055–0.069 ms`**.
- Wave 2 measured GPU pass: **`8.838 ms` p50 / `9.286 ms` max** (`128–160×` above BW floor — ALU/SFU/divergence-bound).
- Root causes: `120` brute-force ray-cone tests/px (`249M`/frame), `5×` FD `corduroy_height()` (`70 sin + 5 cos + 5 pow`/px), `28` SW global loads/px, `6.2M pow(1/2.2)` calls, and zebra-striped two-cone proxy trees.

## 3. Ranked Moonshot Inversions (Built in Wave 3)
| ID | Bet | Mechanism | Expected Delta |
|---|---|---|---|
| **M1** | **Real `foreplay_flora` 16-View Impostor Atlas** | Grow exact `ski_stills.rs` archetypes (`SPRUCE` 31, `FIR` 32); z-buffered multi-threaded bake (`2048×256` albedo+normal+snow mask) + `ImpostorOutlineLut::bake_from_tree_model` | Replaces zebra cones with real branches/needles; kills `72`-cone loop/px |
| **M2** | **`1024²` Sun-Space Alpha-Tested Shadow Map** | Rasterize all `beside(&slope)` instanced quads into `Depth32Float`; sample 4-tap rotated PCF on snow | Kills `48`-cone shadow loop/px (`~2.0 → ~0.1 ms`); adds dappled needle penumbra + cross-tree shadows |
| **M3** | **Analytical Comb Derivative + `matsynth::snow::SNOW_WGSL`** | Differentiate `(0.5 + 0.5 cos(phase))^0.7` analytically; bake `512²` `(h, dh_dx, dh_dz)` HW texture; call real `snow_glint()` from `SNOW_WGSL` | Zero FD taps; exact crystal sparkle matching `common/photo.rs:984` |
| **M4** | **Linear `Rgba16Float` HDR + Hardware sRGB ACES Blit** | Separate linear HDR target (ready for `PixSomaV2GpuRunner`, `SURFACE_FLAG_SSS_SNOW=512`) + hw `Rgba8UnormSrgb` output | Kills `6.2M` SW `pow(1/2.2)` calls; enables `#1053 × #1054` zero-copy hook |

## 4. `megawave` Compression (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)
- **`NOW`:** Land M1–M4 in `crates/foreplay-showcase/examples/carve_live.rs` with zero `Cargo.toml` edits, measure real 3-pass `TIMESTAMP_QUERY` timings + inspect `f0`/`f12`, run fresh `GAP_AUDITOR`, fix every crack via `kintsugi`, critique via `cynic`.
- **`NEXT_WAVE`:** Wire `PixSomaV2GpuRunner` denoising live onto `hdr_tex` + add `SoftwareOmm256` / hero 3D `TreeModel` near-field transition (`<13 m`) + real `ski_stills.rs` `"carve"` side-by-side PNG parity gate.
- **`TRUE_LONG_POLE`:** `x17` RTX 3070 1,000-frame GPU timestamp capture + full dynamic skiers/spray/sluff integration.
