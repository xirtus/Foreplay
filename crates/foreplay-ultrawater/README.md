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
| `src/scene/atmosphere.js` | `scene::atmosphere` | CPU transmittance/coefficients equal the JS (1e-9); LUTs feed the sky test |
| `src/scene/sky.js` | `scene::sky` | sun dir/colour/uniforms equal the JS; `tests/sky.rs` bakes noon, golden hour and the banded tour sky (bit-identical to a live bake) |
| `src/water/OceanSim.js` | `water::ocean_sim` | height std per cascade within 5% of the live demo (3.27/0.38/0.053 m vs 3.29/0.40/0.053 m) |
| `src/scene/noise.js`, `islandHeight.js` | `scene::noise`, `scene::island_height` | 13 312 points bit-exact vs node (`tests/shore.rs`) |
| `src/water/shoreMap.js` (+ worker) | `water::shore_map` | 512² shore / travel / surf arrays bit-identical to the node bake (FNV hash of every f32) |
| `src/water/rockField.js` | `water::rock_field` | rock field + wave paths bit-identical (real procedural rock mesh, hero + 15 cove rocks) |
| `src/water/CoastalMemory.js` | `water::coastal_memory` | contact tile bit-identical; `coastalSampleWGSL(7)` text equal; tick runs on lavapipe |
| `src/water/bakeTextures.js` | `water::bake_textures` | upstream WGSL + recorded layout; runs with mips on lavapipe (no numeric oracle yet) |

Shore fixtures: `ULTRA_WATER_SRC=<abs path> node tools/rec/shore.mjs tests/fixtures/shore [trace dir]`.
| `src/engine/PostFX.js` | `engine::post_fx` | `tests/post.rs`: composite within 2/255 of CPU AgX (itself within 2e-6 of the upstream WGSL evaluated in node, `tools/rec/agx.mjs`); auto exposure settles on the metered mean; bloom pyramid finite, even and odd sizes |
| `src/water/UnderwaterPass.js` | `water::underwater_pass` | pipelines and bindings validated inside PostFX's pass (zeroed water uniforms; not yet judged against the demo) |
| `src/engine/PlanarReflection.js` | `engine::planar_reflection` | texture/oblique matrices equal the JS (`tools/rec/post.mjs`); 7-mip chain carries the drawn colour |
| `src/scene/floaterShadow.js` | `scene::floater_shadow` | sun/floater matrices and biases equal the JS |
| `src/engine/frustum.js`, Gelatin `mat4` subset | `engine::frustum`, `engine::mat4` | culling cases; matrices above |
| `src/water/waterWgsl.js` | `water::water_wgsl` + `shaders/water_*.wgsl` | exact extracted text; block size 2128 B as upstream |
| `packSharedUniforms` (main.js), `src/water/JetWake.js` | `water::water_shared` | wake pack equals node output (unit test) |
| `@gelatin/engine` camera state | `engine::mat4::CameraState` (`water::camera_math` re-exports `engine::mat4`) | reversed-Z / invert unit tests |
| `src/water/OceanSurface.js` | `water::ocean_surface` + `shaders/ocean_surface.wgsl` | polar grids bit-identical to node (FNV hash of vertex and index bytes); `tests/surface.rs` renders the Open ocean view on lavapipe |
| `src/main.js` setup, `registerFrameGraphPasses`, `renderFrame`, `selectView`; Gelatin `mountViewer` frame graph (`hdr-frame.mjs`: MSAA 4 opaque, `dRes` depth resolve, opaque-colour copy, 1x transparent, post) | `app::frame` (+ `shaders/gelatin_depth_resolve.wgsl`), `bin/ultra_water` | `tests/host.rs`: whole Open ocean frame at MSAA 4 and 1 on lavapipe; all 15 views run without validation errors. The frame owns WaveCaustics, WaterQuery (camera water height, floater readback), Floaters + JetPilot, JetWake, Spray and MarineSnow in main.js order |
| `src/scene/composition.js`, `showcaseTour.js`, main.js `sceneSun` / presets / `WATER_PRESETS` | `app::views` (surfRockEye, waterlineState, trackPose from `scene::routes`) | composeView, coast search, surfRockEye, waterlineState, trackPose(t = 0) equal node (`tools/rec/host_views.mjs`, 1e-9) |
| `src/scene/terrain.js` + terrainGeometry, valley, headwaters, ridgeRunoff, valleyVisibility, crags, pier, rockClearance, rocks; Gelatin `computeSurfaceDerivatives` | `scene::terrain` + `shaders/terrain*.wgsl` | `tests/terrain.rs`: island mesh, coast index ranges, rock and foreground meshes, pier, valley, crags, headwaters and the uploaded vertex/model/rock-data/rock-index buffers bit-identical to node (`tools/rec/terrain.mjs`); placement f64 within 1e-14. `tests/terrain_gpu.rs` draws beach and aerial views on lavapipe. Meshlet LOD not ported (full detail). Props and craft are the real builders below |
| `src/scene/groves.js`, `pebbles.js`, `wrack.js`, `intertidal.js`, `reef.js`, `reefVisibility.js`, `shoal.js`; live-build gulls (`scripts/island/gulls*.mjs`) | `scene::{groves, pebbles, wrack, intertidal, reef, reef_visibility, shoal, gulls}` | `tests/props.rs` parity with node (shared helpers now the terrain's: `computeVertexNormals`, `channel`, `riverCenter`, `riverHalfWidth`, `rockClearance`, all with V8 `Math.sin`/`hypot`); `tests/props_gpu.rs` |
| `src/scene/floaters.js`, `floaterMeshes.js`, `jetSkiMesh.js`, `jetSkiFinish.js`, `routes.js`, `navigation.js`; `src/water/WaterQuery.js`, `Caustics.js`, `Spray.js`, `MarineSnow.js` | `scene::{floaters, floater_meshes, jet_ski_mesh, jet_ski_finish, routes, navigation}`, `water::{water_query, caustics, spray, marine_snow}` | `tests/jetski.rs` trajectories within 1e-4 of node; `tests/jetski_gpu.rs` query vs ocean displacement, emitters, grids |
| `src/scene/waterVisibility.js` | `scene::water_visibility` | receiver / reflection culling unit test |
| main.js wiring of the island (`TerrainSystem`, `createShoal`, `WaterVisibility`, gulls) | `app::island::IslandScene` (default in `bin/ultra_water`) | `tests/island.rs`: chase, beach, underwater and river views on lavapipe (query readback, pilot, not black); `tests/ride.rs`: J / WASD / Esc ride, chase camera via `trackPose` + `followOrbit`. Captures of all 15 views: `ultra_water --capture DIR --views ... --frames 120` (~1 s/frame at 1280x720 MSAA 4 on lavapipe). Not ported: gull pipeline prewarm on the boot frame |
| `src/water/riverField.js`, `RiverSurface.js`, `Falls.js` (main.js: `river ??= new RiverSurface(...)` / `falls ??= new Falls(...)` in selectView; inland `uw_transparent` draws `river.draw` + frustum-culled `falls.draw` instead of the ocean) | `water::{river_field, river_surface, falls}` + `shaders/{river,falls}.wgsl`; `Frame::river/falls`, `OpaqueScene::river_valley` (IslandScene hands over `terrain.valley`) | `tests/river.rs`: baked current field (f32 and the uploaded f16), pool grid indices and headwater VB/IB bit-identical to node (`tools/rec/river.mjs`, fixtures `tests/fixtures/uw4-river`); Waterfall view on lavapipe with vs without the water (75% of pixels change). Captures vs the live demo: `round4/river-compare.png` |

## Run

```sh
cargo run --release -p foreplay-ultrawater --bin ultra_water -- --capture out --views "Open ocean,Golden hour" --frames 120
cargo run --release -p foreplay-ultrawater --bin ultra_water                 # window: WASD/Space/E/Q, Shift, drag to look, N/P views, T tour
                                                                             # J ride a jet ski (W/S throttle, A/D steer), Esc/J leave; --sea: no island
```

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p foreplay-ultrawater   # cloud (lavapipe)
cargo test -p foreplay-ultrawater                                                     # Mac / real GPU
```
