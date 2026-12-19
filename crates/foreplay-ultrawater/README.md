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

## Live build (`Build::Live`, worker uw4-live)

The page at gelatin.dev is not the GitHub `src/`: `scripts/photo-web.mjs` pushes
every `src/**/*.js` through 8 `native/realism` stages, 16 `native/photo` stages
and the 45 `scripts/island-web.mjs` stages (32 modules change, +330 KB of JS,
most of the WGSL). The port reproduces both: `Quality::build` / `SceneContext::build`
(`Build::Src` by default, so every parity test above keeps its meaning; the
`ultra_water` binary defaults to `--build live`).

| Tool | What it does |
| --- | --- |
| `tools/live/transform.mjs OUT [--tree T]` | runs the exact stage pipeline (`loadStages` + `islandWeb`) on upstream `src/`; `--tree` assembles a loadable transformed checkout |
| `tools/live/extract-live.mjs` | runs `tools/extract-shaders.mjs` on that tree into `shaders/live/` (only files that differ, plus `squid.wgsl`) |
| `tools/live/materials.mjs` | writes the photo material package (`native/photo/bake.mjs compileMaterials()`, 32 MB) to `data/live/materials.bin` (git-ignored; `ULTRA_WATER_MATERIALS` overrides). Without it the live sky and ocean fall back to src |
| `tools/live/fixtures.mjs` | parity fixtures in `tests/fixtures/uw4-live` |
| `tools/live/surf-fixtures.mjs` | parity fixtures in `tests/fixtures/uw5-surf` (JetWake hull fit, curl tiles/ranges/fold, live `sampleEmitters`) |

All need `ULTRA_WATER_SRC=<abs upstream checkout>`.

| Live change | Rust | Proof |
| --- | --- | --- |
| `reef-fish`, `fish-light`: 18-station fish with rayed fins and corneas, reef species (blue tang, yellow snapper, butterflyfish) by lane, surging orbit, shadowed shoal (`createShoal(..., shadows)`) | `scene::shoal_live`, `Shoal::with_build` | `tests/live.rs`: fish mesh, `sampleShoal` bit-identical |
| `reef-squid`: one squid over the reef (`buildSquid`, `squidPose`, `SQUID_WGSL`) | `scene::shoal_live`, drawn by `Shoal` | squid mesh bit-identical, poses 1e-6 |
| `reef-garden`, `reef-rock`: `extendReef()` brain/scroll/star/elkhorn/whip corals, broken limestone and basalt shelves, coralline patches, chips, plate and tube colonies (`reef.garden`) | `scene::reef::build_reef_for` (`reef_garden.rs`), drawn after the reef | garden positions/normals/colours + indices bit-identical |
| photo `vista`/`staging`, `high-cloud`: sky bake with the photo cloud plate (binding 7), coast cumulus banks | `SkySystem::with_photo`, `PhotoMaterials::upload_sky` | renders; `daylight` is 0 on every release view |
| photo `atlas`: 24-layer sand array (21 photo plates, mineral bed, bubbles), `photoFoam` with mips | `bake_water_textures_for`, `PhotoMaterials::upload_foam` | live `foam_bake.wgsl` on lavapipe |
| ocean surface stages (`speed`, `froth`, `mirror`, `curl`, `breakers`, `foam-detail`, `face-foam`, `wave-light`, photo `waves`/`optics`/`foam`/`sea`/`shore`/`wake`...) | `OceanSurface::with_photo` (live WGSL, `foamPhoto`, `foamBubbles`, `reflectedDepth`), `PlanarReflection.live` (stored depth, oblique Z row) | `tests/live_gpu.rs` |
| WGSL-only changes (bigger `WaterShared` with `jetWater`): ocean init/FFT (`capillaryFade` .009), coastal memory, water query, marine snow, underwater lens/shafts, post UW/composite, gulls | `uw_wgsl!` + `build::current()` | `tests/live_gpu.rs` |
| `selectView`: Beach walk swash amplitude .88, steepness 1.13 | `Frame::select_view` | |
| `rainforest`, `canopy`, `leaf-light`, `grove-blend`, photo `bark`/`leaves`, realism `foliage` (uw5-canopy): broadleaf cloud forest, coastal canopy trees, upland brush, live palms/littoral leaves/thicket/sea grape/marram with `leafUV`/`barkUV`, `closeLeaves`, `fitLeaves`, live `settleGrovesSteps` (river room, 12 m cell sort), `headlandGroves` (roof table `terrain/data/headland_roof.bin`), `fallLeaves` litter, `forestContact`, `packLeaves`/`packRootShade`, `groveBands` distance bands; the live `TERRAIN_WGSL` (modes 9/10/11: `fs_sprays`, `fs_crown`, `fs_grove_transition`, alpha-to-coverage) with the 24-layer photo sand array | `scene::groves_live`, `scene::groves::{build_groves_for, settle_groves_for, grove_contact_for}`, `scene::terrain::canopy`, `pack_scenery_live`, `draw_groves_live` (live only when `TerrainInputs::sand_array` is set) | `tests/canopy.rs` vs `tools/live/canopy.mjs` (fixtures `uw5-canopy`, 1.1 MB): template positions/normals/colours/packed vertices, contact, rootShade, forestContact grid, litter and bands bit-identical; `leafUV` and scrub plant lists within 1e-9 (libm vs V8 `sin`/`pow`, 1 ulp). `tests/canopy_gpu.rs` on lavapipe. Captures: `round5/canopy-compare.png`. Vegetation is placed on the src `islandHeight` (live ground not ported) |

Not ported yet (live): live inland river groves (bracken/riverFern/sedge changes), `springPlants`, `bakeContactStrip` near-contact strip (rockField layers 6-15 are zero), `ridgeScreen` culling, u16 `packSceneryIndices`, the live `islandHeight`/`mountGorge` ground, realism `rocks`/`contact`/`materials` and the tidal cave (`islandHeight` inlet, `cave-*`), plunging-breaker curl sheets (`cs_curl`/`vs_curl`), live Spray/JetWake, river/falls (uw4-river).
| uw5-rocks: live `TERRAIN_WGSL` (realism `rocks`/`materials`/`contact`, photo `surface`, web `rockshader`/`highlands`/`springRock`...: photo-plate basalt, crag joints, lichen, sand plates) on the coast and valley | `TerrainSystem` picks `shaders/live/terrain.wgsl` when `Build::Live` and the photo sand array exist (binding 18 `2d-array`) | `tests/live_gpu.rs` Beach walk + Waterfall |
| uw5-rocks: realism `rocks` + web `shingle`: `weatherBasalt` (cleaved sides, dipping cap, broken exposed tops, continuous sole) and `basaltNormals` in `buildRockGeometry` / `buildForegroundRock` | `terrain::rocks::build_rock_geometry_for`, `build_foreground_rock_for` (fed to the rock field, valley stones and shelter maps) | `tests/rocks_live.rs`: both meshes bit-identical |
| uw5-rocks: realism `rocks` + web `outcrop`: rounded, spalled, peeled crag plates on fine grids near the falls, relaxed beds; the `bake-outcrop.mjs` wall visibility | `terrain::crags::build_crags_for`, `valley_visibility::apply_valley_visibility_for` (`data/valley_walls_live.bin`) | crags (33 256 vertices), tiles, anchors bit-identical |
| uw5-rocks: realism `rocks` `islandHeight` (exposed-ridge wear, `continentalHeight`) + web `grotto` `inletHeight` (tidal-cave inlet in the western headland) | `island_height::island_height` dispatches on `build::current()` (`island_height_live`, `unweathered_height` = src) | 6 400 points, 6 392 bit-exact, worst 4e-16 |
| uw5-rocks: realism `contact`: `bakeContactStrip` (45 m pebble/wrack contact AO), `uw-rock-boundaries` grows to 16 layers, `closeContact` in `pebbleAO` | `scene::contact`, `CoastCpu::near_contacts`, `rock_field::upload_rock_boundaries_layers` | strip bit-identical (src pebbles + wrack) |

uw5-rocks tools: `tools/live/rocks.mjs tests/fixtures/uw5-rocks` (fixtures + `src/scene/terrain/data/valley_walls_live.bin`).

Camera framing (uw5-rocks): the live build does not change any release view's
setup, composition or field of view (`composeView` and the presets are
identical, `fovY` stays 50 deg; only `Sea cave`/cave inspections use 84/73/79
deg and the jet-ski `chasePose` applies only while riding). Registering our
captures against the oracle JPEGs gives, for Waterfall, River, Headwaters,
Aerial, Surf rock, Flotsam, Golden hour and Open ocean, the same map:
horizontal x1.25 about the centre plus +160 px, vertical x1.00 (Lagoon,
Underwater, Breakers: x1.00 / 0 px). An anisotropic stretch cannot come from a
pose or fov change; it is how those oracle frames were captured (equivalent to
a render at aspect 1.42 with the principal point 160 px right of centre,
shown at 16:9). So nothing changes under `Build::Live`; compare those views
with that map in mind (e.g. Aerial's eastern islet is outside the oracle frame).

Not ported yet (live): `rainforest`/`canopy`/`leaf-light`/`grove-blend`/photo `bark`/`leaves`/realism `foliage` (broadleaf cloud forest, understorey, leaf litter: groves.js +23 KB, terrain.js +116 KB and the 153 KB live `TERRAIN_WGSL` with the photo plates), the sea cave itself (`cave-render.mjs` grotto with the baked `__CAVE_MESH__`, cave water/falls/drips, the `Sea cave` view; the inlet terrain is ported), `springRock` (hidden spring passage above the falls), the live valley mesh (`watershed`, `highlands` terrain geometry and runoff colours; the live shader runs on the src valley and island meshes), `ridgeCull`, plunging-breaker curl sheets (`cs_curl`/`vs_curl`), live Spray/JetWake, river/falls (uw4-river).
| Plunging-breaker curl sheets (`curlTiles`, `selectCurlRange`, `foldIndices`, `updateCurl`/`drawCurl`; WGSL `cs_curl` solves 8 wave cycles x 384 stations of the south cove per frame, `vs_curl`/`fs_curl` draw both faces of the thrown lip) | `OceanSurface::curl` (`Curl`, `update_curl` in the ocean compute pass, drawn after the surface), `BreakerSheet` | `tests/surf.rs`: tiles, ranges and fold indices equal node; `tests/surf_gpu.rs`: Beach walk / Pier dive / Surf run solve folding stations (heads up to 1.53 m), draw without validation errors |
| Live `Spray`: `vs_spray_sheet` (8 x 384 x 8 parcels torn off each solved lip), photo spray plate (binding 12), pier-shadowed veils (13/14), lip-spray breakers, hull-contact jet ski chines and rails, pile spray; `sampleEmitters` with 64 fine 12 m pier-cove buckets | `Spray::with_live`, `set_sheet`, `sample_emitters_for` | emitters + sectors bit-identical (`tests/surf.rs`) |
| Live `JetWake`: hull water-plane fit (`jetWater`: sea y, slopes, closing pressure) from `pilot.body`; `rockParams.w` = last impact + 1 | `JetWake::update_hull`, `pack_water` (uploaded after the src slab), `HullWater` | 40-step wake pack equals node (1e-5) |
| Falls WGSL (only `WaterShared` grew) | `uw_wgsl!("falls.wgsl")` | Waterfall view |

Not ported yet (live): `rainforest`/`canopy`/`leaf-light`/`grove-blend`/photo `bark`/`leaves`/realism `foliage` (broadleaf cloud forest, understorey, leaf litter: groves.js +23 KB, terrain.js +116 KB and the 153 KB live `TERRAIN_WGSL` with the photo plates), realism `rocks`/`contact`/`materials` and the tidal cave (`islandHeight` inlet, `cave-*`). Live `RiverSurface` (worker uw5-surf checked): its deltas (outlet bend `outletShift` +54 m, 232-row three-LOD pool grid, `fs_mouth`, spring film/cells at the falls head, eddies) sit on the live valley (`valley.js` `mountGorge`, `headwaters.js`), which the terrain does not build yet, so the src river stays; port both together. Live ocean parameters equal src apart from `capillaryFade` and the init/FFT WGSL already ported, so remaining wave-shape differences against the oracle are not a parameter delta. The live ocean grid's u16 packing + per-band frustum culling (`packPolarGrid`, `polarBands`, `drawSector`) is a draw-cost change only and is not ported; nor are the cave / close-foam cap surfaces.

## Run

```sh
cargo run --release -p foreplay-ultrawater --bin ultra_water -- --capture out --views "Open ocean,Golden hour" --frames 120   # --build src|live (default live)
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
new waves would be sub-centimetre capillaries below a pixel).

## Compare Triton and Neptune

This reference host can draw Triton's native water, Neptune's ocean with
screen-space optics, or Neptune's ocean with hardware ray queries against the
island terrain and pier. The waterfall selector swaps Triton's curtain and
spray for Neptune's falling ribbons, streaks and GPU-simulated impact particles
on the same sill. The river and pool use the same surface in both modes.

`--ocean triton|triton-rt|neptune|neptune-rt` and `--falls triton|neptune`
work in the window and in headless captures. The default remains Triton.
Ray tracing requires an adapter with wgpu ray queries and opaque scene geometry.

Use `--ocean triton-rt` for the shared look. Triton's coastal wave travel,
curling breakers, foam, swash, jet-ski buoyancy and wake supply the surface.
Local hardware rays augment the surface reflections and shadows. The mode
defaults to Neptune's coastal clarity and waterfall, with separate
`--clarity triton|neptune` and `--falls triton|neptune` switches.

```sh
target/release/ultra_water --ocean triton-rt --view "Jet ski chase"
target/release/ultra_water --ocean triton-rt --capture captures/hybrid-ride \
  --jet-ski-replay --bench-json captures/hybrid-ride/timing.json
```

In the window, press J to toggle the ride, use W/S for throttle and reverse,
and A/D to steer. The capture replay sends those same keys, waits for the
native water query between steps, and reports ride and wake telemetry.

Build once, then run a fresh process for each side of a matched capture:

```sh
cargo build --release --locked -p foreplay-ultrawater --bin ultra_water
target/release/ultra_water --view "Pier dive" --capture captures/triton \
  --width 960 --height 540 --quality desktop --ocean triton --falls triton \
  --warmup 45 --frames 120 --bench-json captures/triton/timing.json
target/release/ultra_water --view "Pier dive" --capture captures/neptune-rt \
  --width 960 --height 540 --quality desktop --ocean neptune-rt --falls triton \
  --warmup 45 --frames 120 --bench-json captures/neptune-rt/timing.json
```

Repeat on `Open ocean`, `Breakers`, and `Waterfall`. Use the same material
pack or fallback for every run, and compare the waterfall with `--falls neptune`.
`--bench-json` accepts one view per process and records frame count, fixed
simulation time, CPU encode time, drained frame latency and GPU pass timings
when supported. Image readback and PNG encoding are outside the measurement.
The GPU times describe this integrated frame. Triton's FFT still drives
shared caustics, coastal effects, underwater rendering and gameplay in Neptune
ocean modes. Neptune's reported resource sizes cover its own solver, renderer
and bridge textures. They exclude scene acceleration structures and driver
overhead.
