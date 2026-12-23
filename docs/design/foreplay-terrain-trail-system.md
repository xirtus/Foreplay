# Terrain weathering, trails, and roads

Foreplay should give a coast, an eroded hill and a maintained road different
geometry for a reason. A gully starts where runoff concentrates, a rock bench
follows the exposed slope, and a BMX roller has a designed approach and exit.
The terrain, Causeway, Flora and Neptune tools should share those decisions
when a scene is saved, loaded and played.

## Authoring and cooking

1. Bind a metric terrain source and a versioned recipe. Use the terrain preview
   to inspect the editable footprint, grade changes, drainage paths and
   protected supports. Commit through the same scene command used for undo and
   redo. Leave existing scenes with their chosen terrain recipe.
2. Shape broad hills and valleys before weathering the surface. Use accumulated
   downslope contributing area to decide where runoff can cut. Shape terraces
   through a range of elevation bands that varies across the slope. Suppress
   their effect on flat ground, steep escape slopes and channel bottoms.
   Weight bedrock detail by slope and exposure. Rotate or warp noise along the
   strata so adjacent surfaces do not repeat the same contour.
3. Fit corridors to the accepted terrain. Fix bridges, river beds, ford shoals,
   building pads and road connections before changing their surroundings.
   Generate profile, visible triangles and support from one corridor revision.
   Use the road or trail edge to generate cut, fill, verges, ditches and
   retaining edges. Use a bounded second terrain pass where the corridor
   changes local runoff.
4. Give water named destinations. Keep bridge deck drains apart from bed
   support and from water flowing under the bridge. Resolve the receiving
   Neptune grid cell in world metres. Sum rainfall, surface storage, accepted
   water, any queued remainder and loss terms before accepting the fixture.
5. Scatter Flora and existing rock and prop assets from the resulting surface.
   Stable placement keys should survive a recook. A dry ridge, shaded cut, wet
   gully and compacted tread carry different densities. Control the mesh and
   material detail by distance. Keep visible large relief in geometry and
   use MatSynth detail below the resolution the camera and the physical
   contact can resolve.
6. Render each accepted fixture from a paired camera and replay at least one
   vehicle or rider line. Export the terrain profile, contacts and water
   receipts so a subsequent cook can be compared without using the gallery.

## Foreplay entry points

| Tool | What to submit | Stored result |
| --- | --- | --- |
| `foreplay/terrain_preview` and `foreplay/terrain_commit` | Terrain heightfield in metres, an optional footprint, [TerrainForge ground profiles](terrainforge.md), hillside weathering, and protected corridors or pads | Immutable source, recipe and accepted terrain, with downhill continuity checked at requested outlets |
| `foreplay/road_plan_family` | Family, durable corridor key, XYZ centerline, terrain and optional commit | Combined native support preview. A commit saves each carriageway and its stable support ID in one undoable edit. |
| `foreplay/road_route_bmx` | Terrain tile, start and finish and optional excluded samples for rivers, roads and landmarks | Suggested singletrack spline and dirt profile for review |
| `foreplay/road_create`, `foreplay/road_update` and `foreplay/road_cook` | Authored or suggested spline and optional BMX profile | Saved road with physical rollers, dips and berms, and the same refined triangles for render and collision |
| `fernbank_island --paved-causeway` | Existing Fernbank scene and its local RainGame 601 mount | Interactive south-coast fixture with the weathered terrain and supported deck |
| `fernbank_island --paved-replay <output-dir>` | The repeatable native fixture | Dry and wet car traces, support vertices, landscape captures, outfall ledger and reloadable terrain |

The road-family command returns metric lane intervals and paint rules alongside
its scene-node bindings. Foreplay draws the saved paint against the cooked
road surface. Divided layouts cook
parallel support today. Interchange merge edges, ramp transitions and driven
traffic behavior need a separate native acceptance run.

The optional routed trail respects a supplied protection mask. A cook can refuse
a route through a continuous stream or an occupied corridor. Artists can place
their own control points when they need an exact approach, line or landing.

## Corridor families

| Family | Geometry and surroundings | First acceptance pass |
| --- | --- | --- |
| Rural paved road | Rounded crown, curve banking, shallow settlement, verges and ditch or scupper. Paint follows measured chainage. | Fernbank coastal bend and both bridge grade ties. Confirm the original Alpine ford bed remains separate. |
| Town and arterial | Surveyed curb, driveway transitions, drainage inlet, marked speed table and selective paint or reflectors. | Compare wet and dry street runs with an inlet capacity test and pedestrian clearance. |
| Divided highway and freeway | Independent crossfall by carriageway, tapered ramps, exit gores, beams and stacked deck supports. | A limited interchange with a merge and exit, independent water and support identity and stable tile seams at speed. |
| Country and service tracks | Draw a centreline with compacted tire paths, varied center, seeded gravel, asymmetric swales and plants seated on the shaped shoulders. | Reuse Timber Camp’s loaded wheel witness and verify a second landscape from one saved corridor. |
| BMX and natural-surface trails | Follow trail intent through bends, rollers, bowls and dips. Derive bank transitions from curvature and speed, then fit soil transitions and water bypasses to the adjacent slope. | Verify continuous terrain joins, signed profile changes, speed through a berm, and a draindown after a paired rain pulse. |

A terrain tile with incompatible slope, an obstructed crossing or a wet route
with nowhere to drain should retain the source and return a useful diagnostic.
Use erosion presets on new or explicitly recooked ground within their supported
biome and slope range. Keep deliberate terrain features stable, including the
flat village square, settlement pads and existing bridge elevations.

## Verification and review

- Sample the same fixed points before and after. Compare protected samples
  bit for bit. Record changed area, peak and RMS signed change, incremental
  gradient, downhill connection and tile boundary continuity.
- Verify the paved, dirt and bike contacts against their drawn triangles.
  Keep wheel travel, slope, bank, clearance and the route distance in the
  receipt. A camera angle can reveal the shoulder and the cross-section can
  resolve its true shape.
- Check dry, wet and grazing-light frames on the same supported renderer.
  The native test scene proves the geometry and water handoff. Use mounted
  Oxide as the reference for the cohesive material, rock and vegetation quality.
- Record mesh size, cook latency and frame budgets before enabling finer
  terrain work across streamed tiles. Measure at the same camera and settings.

[Hillside recipe and runoff controls](causeway-hillside-weathering.md) ·
[Causeway project review](foreplay-road-tool-review.html) ·
[Road corridor design](foreplay-road-corridors.md) ·
[Causeway paved-road plan](https://github.com/xirtus/causeway/blob/main/docs/paved-road-plan.md)
