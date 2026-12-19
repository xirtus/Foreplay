# foreplay-ultrawater

A Rust (wgpu 30) port of **Ultra Water**, the Gelatin WebGPU island:
<https://github.com/IanCadle/gelatin-ultra-water-native> (MIT, (c) 2026 Humpalumps),
built on [Gelatin](https://github.com/IanCadle/Gelatin) (MIT, (c) 2026 Ian Cadle).
Live demo: <https://gelatin.dev/showcase/ultra-water>.

The ported code stays MIT. Keep `LICENSE-ULTRA-WATER`, `LICENSE-GELATIN` and
`THIRD_PARTY_NOTICES.md` with every copy.

## Method

1. **Faithful first.** The JS builds its WGSL at run time; `tools/extract-shaders.mjs`
   writes the exact text into `shaders/`. `tools/rec/recorder.mjs` is a fake
   `GPUDevice` that records every buffer, texture, layout, pipeline, upload and
   dispatch an upstream module makes, which gives the spec for the Rust host code.
2. **Live oracle.** The real demo is the reference. A small hook injected before
   the page boots adds `COPY_SRC` to the `ocean-*` textures, so their contents
   can be read back from the running demo and compared with ours (see
   `tests/ocean_sim.rs`). Views are compared side by side by name
   (`?view=Jet+ski+chase&clean`).
3. **Then improve.** Once a system matches, its better ideas move into Neptune.

## Status

| Upstream | Rust | Proof |
| --- | --- | --- |
| `src/engine/mipgen.js` | `gpu::mipgen` | used by the ocean test |
| `src/water/OceanSim.js` | `water::ocean_sim` | height std per cascade within 5% of the live demo (3.27/0.38/0.053 m vs 3.29/0.40/0.053 m) |
| `src/water/waterWgsl.js` | `water::water_wgsl` + `shaders/water_*.wgsl` | exact extracted text; block size 2128 B as upstream |
| `packSharedUniforms` (main.js), `src/water/JetWake.js` | `water::water_shared` | wake pack equals node output (unit test) |
| `@gelatin/engine` `mat4` | `water::camera_math` | reversed-Z / invert unit tests |
| `src/water/OceanSurface.js` | `water::ocean_surface` + `shaders/ocean_surface.wgsl` | polar grids bit-identical to node (FNV hash of vertex and index bytes); `tests/surface.rs` renders the Open ocean view on lavapipe |

## Run

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p foreplay-ultrawater   # cloud (lavapipe)
cargo test -p foreplay-ultrawater                                                     # Mac / real GPU
```
