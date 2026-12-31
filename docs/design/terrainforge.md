# TerrainForge terrain realism

TerrainForge adds metre-scale relief to an authored or surveyed surface. The reference landscape is the target for scale and composition: a readable ridge silhouette, uneven soil in the foreground, broken rock at transitions, and vegetation seated in the ground. The Neural Terrain Paint screenshot is a reference for interactive shaping and layer visualization. Its application labels and controls describe Houdini’s interface. [SideFX Neural Terrain Paint](https://www.sidefx.com/contentlibrary/neural-terrain-paint/)

## Every map starts here

`landform::MapConfig` grows a whole piece of land in one call, and it is where every Foreplay map starts:

```rust
let map = MapConfig { seed: 7, size_m: 800.0, ..MapConfig::new(MapPlace::Highland) }.grow()?;
```

| Need | Use |
| --- | --- |
| Kind of country | `MapPlace::Highland`, `Canyon`, `Badlands`, `Alpine` |
| Another map of the same kind | `seed` |
| A map with its own shape (island, survey) | `grow_on(&height_field)`, with `paths.sea_m` for a coast |
| Height for gameplay | `GameMap::height(x, z)`, `GameMap::height_field()` |
| Trails, climbs, ledges and jumps | `map.land.paths`, `paths.*` settings, `map.land.trodden` |
| Dirt roads | `roads` for automatic ones, `routes` for pins of your own, `map.land.routes` |
| Trails around buildings and trees, or to a place | `paths.obstacles`, `paths.places` |
| Colour, grass, trees, snow | `map.ground` |
| An editable graph | `nodes()`; the editor's **New Map** button uses it |

The ledges and dirt jumps need cells of about 0.25 m; on a 1 m grid the trails and roads are there but the ledges are coarse. Growing a 2048 by 2048 map takes about 20 seconds on four cores, so a game grows it once and keeps the result, as `crates/foreplay-showcase/src/wild.rs` does under a name made from `landform::cook_id()`. Pictures: `cargo run --release -p foreplay-terrain --example terrainshot -- map-highland roads out.png 2048 1600`.

A coarse map gets its ledges as shapes of their own instead: `crates/foreplay-showcase/src/ledge.rs` grows shelves up Trail Island's escarpment and its bare rock walls, each in reach of the one it grew from (`Shelf::reaches`), draws them as broken rock and gives gameplay the same shapes to stand on (`Shelf::blocks`).

## Research and design decisions

| Reference | What Foreplay can use |
| --- | --- |
| C++ HighMap and SoilMachine | Use contributing area, slope, moisture and substrate resistance to explain where runoff cuts. Keep eroded and deposited material available to materials and vegetation. HighMap’s license file and README describe different licenses. SoilMachine declares MIT. Both were studied as references. [HighMap implementation notes](https://ottolink-dev.github.io/HighMap/md_docs_2content_2dev_2hydraulic__stream__log.html) · [SoilMachine](https://github.com/weigert/SoilMachine) |
| C++ Desertscapes and SideFX wind examples | Transport loose sand over an independent bed, account for lee shelter, and relax slip faces. The existing Foreplay aeolian solver handles transport. The Desert profile calls it during the cook and adds a separate band of wind-aligned bedforms where the mesh can resolve them. [Desertscapes paper and code](https://aparis69.github.io/public_html/projects/paris2019_Deserts.html) · [SideFX sandpiles](https://www.sidefx.com/docs/houdini/heightfields/sandpilesadvanced.html) |
| Houdini Terrain Foundations, PEGASUS and the Biome Demo | Establish larger landforms first. Apply erosion and thermal slumping at the intended scale, inspect flow/debris/bedrock layers, then use those layers to drive materials and instance placement. Use localized masks and protected zones when fitting a road or watercourse. [Terrain Foundations](https://www.sidefx.com/tutorials/foundations-terrain/) · [PEGASUS landscape](https://www.sidefx.com/tutorials/project-pegasus-landscape-creation/?collection=884) · [Biome Demo](https://www.sidefx.com/contentlibrary/biome-demo/) · [Erosion workflow](https://www.sidefx.com/docs/houdini/heightfields_cop/erosion) |
| Blender A.N.T. Landscape, BlenderGIS and The Nature Generator | A.N.T. demonstrates grid generation and erosion. BlenderGIS brings in georeferenced DEMs. The Nature Generator shows how terrain, water, material effects and vegetation can share an authoring workflow with configurable mesh and texture detail. It is a paid add-on. [A.N.T. source](https://github.com/blender/blender-addons/tree/main/ant_landscape) · [BlenderGIS DEM workflow](https://github.com/domlysz/BlenderGIS/wiki/Import-DEM-grid) · [Nature Generator documentation](https://superhivemarket.com/products/the-nature-generator/docs) |
| Unreal Landscape, Mesh Terrain, Electric Dreams and City Sample PCG | Match border heights across sampled tiles, preserve mesh features such as overhangs separately, and compose terrain, roads, ground cover and asset exclusion rules. Study the creek in `ElectricDreams_PCGCloseRange`, the open spline in `ElectricDreams_PCGDitchAssembly`, and the terrain→road/highway→ground stages in City Sample. [Landscape technical guide](https://dev.epicgames.com/documentation/unreal-engine/landscape-technical-guide-in-unreal-engine) · [Mesh Terrain](https://dev.epicgames.com/documentation/unreal-engine/mesh-terrain-in-unreal-engine) · [Electric Dreams levels](https://dev.epicgames.com/documentation/unreal-engine/electric-dreams-environment-in-unreal-engine) · [City Sample PCG](https://dev.epicgames.com/documentation/unreal-engine/city-sample-pcg-for-unreal-engine) |
| Three.js and JavaScript terrain tools | Three-geo demonstrates DEM-backed meshes. Martini (ISC) is a reference for adaptive triangulation at a measured vertical error. NASA’s 3D Tiles Renderer (Apache-2.0) shows shared elevation textures with displaced subtiles. Compare adaptive export against Foreplay’s existing sparse clipmap and keep road support on the accepted triangles. [Three-geo](https://github.com/w3reality/three-geo) · [Martini](https://github.com/mapbox/martini) · [TerrainRGBMeshPlugin](https://gkjohnson.github.io/tools/docs/3d-tiles-renderer/three/plugins/TerrainRGBMeshPlugin/) |

These references informed an original implementation. Foreplay’s runtime acquired no external code, assets, sample terrain or dependencies from them.

## Unreal map measurements

Read-only measurements on the existing mounted landscape grids show how little a single roughness target would say about different sites. Slope is the magnitude of the central-difference gradient in degrees. Local relief is the absolute height difference from the mean of the four adjacent samples, which cancels an ideal planar grade. The sample locations are spaced at 3 m and their derivatives use the 1 m native neighbors. These are terrain data measurements across each map, including any water or technical flats.

| Mounted landscape | Grid pitch and extent | Slope median / p95 | Local relief median / p95 |
| --- | --- | --- | --- |
| `mst_pro_island` | 505 × 505 at 1 m | 15.96° / 40.64° | 1.91 / 13.88 cm |
| `Map_Save_WorldPartition` | 2017 × 2017 at 1 m | 9.72° / 28.52° | 0.98 / 5.08 cm |
| `LI_Save` | 64 × 64 at 0.09 m | 0° | 0 cm |

The source-free Electric Dreams archive verifier independently rechecked **2,064 height tiles**, of which **1,420 were nonflat**, and **510,976 adjacent sample pairs** across 516 proxies. These are geometry references. To compare foot and tire contact, sample the actual supported triangles. The Timber Camp survey demonstrates the need to track the base heightfield, the visible ground and the road/collision surfaces individually. [Electric Dreams elevation receipt](../ports/electric-dreams-env/elevation.json) · [Timber Camp terrain survey](foreplay-road-tool-evidence/oxide-visual-reference/terrain-source-report.json)

The mounted measurements came from `port_mounts/port-archives/hyper-mst/scene`, with extents in `world.json` and `maps_extra.json`. Source identities below tie the measurements to the exact little-endian height grids.

| File | SHA-256 |
| --- | --- |
| `landscape_mst_pro_island.f32` | `3f31b05f1f093c6106d11e390ab27c86fb106883522844b85b6269ce53c2a471` |
| `landscape_map_save_worldpartition.f32` | `77ad50a5d7a185dc3262a396ddd02a0e6871fab7e335764f35540256e8977cd8` |
| `landscape_li_save.f32` | `395a498b2f2d6a4514000de071764a8588a2f929b8f11e11640e020385b17c60` |

## Authoring a terrain tile

Use `foreplay/terrain_preview` with a metric `source` heightfield (world XZ, Y-up) and a recipe. Pass the same request to `foreplay/terrain_commit` to apply the accepted result as one undoable scene edit. The stored source and recipe allow a deterministic reroll. Fernbank’s paved Causeway route cooks the Meadow profile with existing hillside weathering before it fits the road. The recipe also works with the existing RockForge ridge and cliff placements.

```json
{
  "version": 1,
  "seed": 72,
  "max_delta_m": 0.9,
  "max_added_grade": 0.24,
  "features": [
    {
      "kind": "naturalized_ground",
      "id": "dry-basin",
      "profile": "desert",
      "strength": 0.85,
      "wind_direction_deg": 65
    }
  ]
}
```

| Profile | Terrain changes |
| --- | --- |
| `meadow` | Gentle rolling relief with smaller variations in open soil and sparse burrow-like cuts and spoil on resolved ground. |
| `forest` | Shorter, stronger floor relief and more pronounced pit-and-spoil features. Loose-soil relief fades on steep faces. |
| `desert` | Shallow incisions, desert-floor relief, and directional sand redistribution with shorter asymmetric bedforms. The wind angle increases from +X toward +Z. |
| `maintained_grade` | Centimetre-scale variation for graded ground, verges and lots. Set `max_added_grade` to the allowed change for the site. Causeway supplies street crowns, crossfall, curb and ditch geometry, and the driven surface. |

Use `protected_pad` and `protected_corridor` for surveyed supports, road and river beds, plazas or foundations. `drainage_probes_xz_m` preserves the baseline downhill terminal at each specified location. Use `weathered_hillside` for drainage-connected incision and broad bedding, and explicit RockForge geometry for cliffs with exposed faces or overhangs. Terrain processes fade at the tile perimeter and clip to the editable footprint. Each relief band begins fading below seven source samples per wavelength and turns off at four. The forest and meadow pit features therefore belong to dense near-field geometry or materials at an appropriate viewing scale.

## Landforms from rock layers

`foreplay_terrain::landform` shapes a coarse height field by the rock under it. Each step is a plain function and a terrain graph node.

- `Bedrock` is a stack of beds with their own thickness, hardness and tone, tilted and folded across the map. `bedrock.bed_at(height - bedrock.shift(xz))` names the bed at any point, so caves and cliffs can share one geology.
- `carve_bedrock` (node `CarveBedrock`) grows a drainage network, cuts channels with it, and lays the valley walls back at the angle each bed can hold. Hard beds stand as cliffs and soft beds lie as slopes. Loose rock then collects below the cliffs at its angle of repose, and streams keep their beds clear.
- `terrace`, `distort_field` and `feature_mask` cut benches, bend ground sideways without folding it, and select by slope, height, facing, openness or hollows.
- `paint_ground` turns those layers into colour, roughness and plant cover for four looks.
- Any node can be limited by a mask with `TerrainGraph::set_node_blend`.

### Roads and trails in the same pass

`carve_with_routes` (node `CarveWithRoutes`) forms the land and its `RoadSpec` routes together.

1. The route follows the carved valleys between its pins, within the climb you allow.
2. It is cut into the hill and built out on loose fill. The wall above a cut lies back to what its beds hold, and scree stops at the road.
3. The hillside above drains into the ditch. The ditch deepens with its water, and streams, low points and spaced culverts pass that water under the road.
4. Each culvert washes a gully into the slope below, down to the next stream.

The output has one `RouteStation` per metre (centre, grade, bank, width, cut or fill, and the area that drains onto each side), the water crossings, and the masks `road_footprint`, `road_compaction`, `road_fill_m` and `road_washed`. Causeway draws the road surface from these. A BMX profile adds rollers and berms to the ground, so do not add them again on a surface that starts from this terrain. `RouteCarveOutput::erosion_change` keeps later erosion off the travelled surface.

`LandRoute::rough` goes from `0`, a kept road, to `1`, one that is hard to drive: wandering ruts, potholes, slanted rain channels, stone windrows and a lean that changes side. `LandRoute::jumps` builds dirt jumps on the straight parts of a BMX trail. The gap and the landing follow from the lip angle and the rider's speed, and `FormedRoute::jumps` lists them.

`CarveConfig::soil_m` lays soil on the slopes, so ledges show only in uneven, broken stretches.

### Paths the land finds itself

Set `RouteCarveConfig::paths` to wear a network of paths into the land. Places worth reaching are joined to their neighbours, and each kind takes the way that is cheapest for it. Trodden ground is cheaper, so paths join and branch. Bike trails are the most common, and each place also gets a downhill run of its own that keeps clear of the other paths.

| Kind | Shape |
|---|---|
| `Track` | Two deep ruts, 2.7 m wide, on gentle ground |
| `Bike` | Winding BMX trail with rollers, berms and small jumps |
| `Animal` | Narrow and faint, across steep slopes and between trees |
| `Climb` | Narrow ledges up a wall, a hop apart, listed in `LandPath::ledges` |

`shelves` breaks that share of every wall into small shelves that rise and dip along it, so a wall has many ways up. They are cut in at least 2.2 m apart, or 9 grid cells on a coarse grid.

Pass trees and boulders that are already placed as `obstacles`, and spots that must be reached, such as cave mouths, as `places`. `paint_ground` keeps trees off every path. `RouteCarveOutput::paths` has the stations of each path, whose `wear` runs from `0`, a line of bent grass, to `1`, bare packed ground. The mask is `path_trodden`. A grid cell wider than a path draws it wider and fainter, so ledges need cells of about 0.25 m or less.

Fill higher than `bridge_height_m` is marked as a bridge and the valley stays open; no bridge is built. A pin across a cliff forces deep cuts, so check `cut_m` on the stations.

`carve_bedrock` works well before `erode_layered`: feed `1 - hardness` as the erodability mask and set `strata_hardness` to zero, so the beds are counted once.

Compare the older noise and erosion chain with the new one on the same starting ground:

```sh
cargo run --release -p foreplay-terrain --example terrainshot -- canyon old /tmp/old.png 1024 1280
cargo run --release -p foreplay-terrain --example terrainshot -- canyon new /tmp/new.png 1024 1280
```

The scenes are `canyon`, `alpine`, `badlands`, `highland`, `trail` and `crag`. Use `roads` in place of `new` for the routes and paths. These nodes run on the CPU; a strict GPU graph reports an error for them.

## Benchmarks still needed

- Establish regional fixtures using a bare-earth DEM, its horizontal and vertical datums, source sample spacing, soil and bedrock mapping, and prevailing winds. Preserve measured grades and use a separate layer for features below the survey resolution. [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) · [National Geologic Map Database](https://ngmdb.usgs.gov/nationalgeology/) · [NRCS SSURGO](https://www.nrcs.usda.gov/resources/data-and-reports/soil-survey-geographic-database-ssurgo)
- Capture one region from the same fixed wide and ground-level cameras in Foreplay and Unreal. Compare slope and local relief distributions by surface class, lee and windward slopes, outlet continuity, triangle-to-contact error, road crossfall, and height/normal agreement at streamed tile edges. A pit-and-spoil model represents displaced soil. Species-specific burrow shapes or an exposed root plate need separate authored or ecology-driven geometry. [UC IPM burrow identification](https://ipm.ucanr.edu/home-and-landscape/pocket-gophers/) · [Forest pit-and-mound study](https://people.geo.msu.edu/schaetzl/PDFs/Valtera-Schaetzl2017.pdf)
- Compare cook latency, frame and GPU time p50/p95, resident mesh and texture bytes, and streamed bytes on the same hardware and viewing path. Existing clipmap and RockForge mesh paths are the baseline for measuring adaptive LOD. [Foreplay terrain and road verification](foreplay-terrain-trail-system.md) · [CDLOD](https://github.com/fstrugar/CDLOD/blob/master/cdlod_paper_latest.pdf) · [meshoptimizer](https://github.com/zeux/meshoptimizer)

## From rock to ground cover

The editor's **New Map** and direct `MapConfig::grow` both call
`paint_ground`. Every painted map now exports `ground_moisture`,
`ground_sunlight`, `ground_nutrients`, `ground_debris` and
`ground_weathering`. These are normalized suitability estimates. They
use the carved soil depth, rock hardness, drainage channels, scree, slope,
local horizons, aspect and traffic. A second pass over the original canopy
estimates shade and competition without depending on traversal order.

Both terrain backends sample these weights in the output node. For painted
maps, scatter kinds 0, 1 and 2 mean woody cover, low vegetation and debris.
Unpainted graphs retain the previous kind distribution. Roads and paths
suppress scatter on their travelled footprint. Rebuild older generated maps
to obtain the new masks. Existing authored scenes stay as saved.

Open an offline comparison of all four presets with

```sh
cargo run --locked -p foreplay-terrain --example ecology_atlas -- terrain-atlas.html
```

### After construction

[GameMap::advance_succession](../../crates/foreplay-terrain/src/landform/succession.rs)
can run on a weather event or a day boundary. It consumes the persistent
contact trail and the current WorldField. Save the serializable history
with that map. The caller chooses the weather interval. A static map does
not advance time. The default cook produces initial cover and exposure,
without scheduling a second hydrology simulation. [Spatial Instinct](../ai/SPATIAL_INSTINCT.md)
explains how walkers read a changing surface.


The default map presets feed the slope and patch solver with 2.5 m of soil
for Highland, 0.75 m for Alpine, 0.32 m for Canyon and 0.18 m for Badlands.
These are artistic depth parameters. Existing authored carve nodes retain
their values, including exposed bedrock at zero. Regenerating a preset from
a seed can change terrain and routes. See the [offline atlas](../ai/SPATIAL_INSTINCT.md#offline-inspection).

### Trail Island

The default game keeps four bytes per terrain cell in the Trail Island
cache. They store tree cover, grass cover, debris suitability and the
share of generated terrain. Near authored structures that share fades
to zero. Repainting the forest after laying out the skate park still
uses the same grid. The tree fallback respects bare ground, grass picks
use local carrying capacity, and the upland rock clusters use debris
suitability. The cache key includes the recipe and the island adapter.
Other island layouts keep their existing placement rules.
