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
| main.js wiring of the island (`TerrainSystem`, `createShoal`, `WaterVisibility`, gulls) | `app::island::IslandScene` (default in `bin/ultra_water`) | `tests/island.rs`: chase, beach, underwater and river views on lavapipe (query readback, pilot, not black); `tests/ride.rs`: J / WASD / Esc ride, chase camera via `trackPose` + `followOrbit`. Captures of all 15 views: `ultra_water --capture DIR --views ... --frames 120` (~1 s/frame at 1280x720 MSAA 4 on lavapipe). Not ported: RiverSurface / Falls (inland views have no river water), gull pipeline prewarm on the boot frame |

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

## Ultra tier

`ultra_water --quality ultra` (`Quality::ultra()`, code in `src/ultra/`, hooks
marked `// uw4-beyond`) goes past the browser original with what a native build
can afford: no 16 ms JS frame, no tab memory budget, readbacks whenever we like.
`Quality::desktop()` stays the faithful port (`ultra: None`; every parity test
unchanged). `--ultra "ss=2,angular=768,whitecaps=1,refl=0.5,shadow=4096,float=2048,spray=150000"`
overrides single knobs for A/B runs. A/B captures: `round4/beyond-<view>-{desktop,ultra}.png`,
sheet `round4/beyond-ab-sheet.png`.

Per-frame cost, mean of two 30-frame runs on lavapipe (4 shared cores): desktop
660 ms Breakers / 190 ms Open ocean, full Ultra 1390 / 555 ms (2.1x / 2.9x).

| Upgrade | What improves physically | Cost on lavapipe (1280x720) |
| --- | --- | --- |
| Ocean grid 768 angular steps (upstream 384) | Vertex spacing 0.8 % of range instead of 1.6 %: the vertex `lod` drops one mip, so the 85 m / 12 m cascades' short crests and their choppy (Gerstner) asymmetry are real geometry; upstream fades breaker pitch / orbit compression with `k * cell`, so steep breaker faces survive twice as far out | +60 ms Breakers, +80 ms Open ocean (4x vertices) |
| 2x2 supersampling, gamma-correct resolve | Integrates sun glitter, foam lace and crest normals over the pixel like a sensor (MSAA only covers the opaque pass); halves the pixel footprint that gates upstream's centimetre ripples and foam cells | +580 ms Breakers, +270 ms Open ocean (4x pixels) |
| Wind-calibrated whitecaps | Deep-water foam bias follows Monahan & O'Muircheartaigh (1980) `W = 3.84e-6 U^3.41` (0.69 % at 9 m/s, Beaufort 5) from an async readback of the Jacobian memory every 30 frames, instead of upstream's fixed bias (~0.1 %); decaying patches trail each breaking crest | within noise (1.5 MB async readback + 64k-sample sort every 30 frames) |

Measured and not shipped (no visible change on the water in the six A/B views):
full-size planar reflection (`refl=1`), 8192 / 2048 shadow maps (crisper palm
shadows on the sand only), 400 000 spray emitters. Not attempted: 512² cascades
(each cascade's extra band is already covered by the next, finer one; the only
new waves would be sub-centimetre capillaries below a pixel), ray-query
reflections (planar + sky cube already cover what the views reflect).
