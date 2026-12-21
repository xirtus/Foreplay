# Causeway BMX singletrack

Causeway grades the trail on terrain already supplied by the scene. The base heightfield may come from the terrain recipe's erosion and weathering cook. The singletrack author chooses anchors and the width of the grading footprint. Dirt holds the same surface identity used by the ordinary road tool. The optional BMX profile adds rideable relief to the shared render and contact triangles.

## Authoring

In the Causeway editor, enable **BMX singletrack** and place control points. The starting preset is 2.5 m across the tread with a 0.4 m shoulder. Assign a terrain tile, preview the fitting results, and commit the scene command. Use the saved corridor's spacing, roller height, dip depth and berm height for subsequent edits.

In the harness, provide dirt and a `bmx` object on `foreplay/road_cook` and `foreplay/road_create`. The four metric keys are optional in a tool request. An empty object selects the preset. `foreplay/road_route_bmx` accepts start and goal XZ pins plus the terrain. Give it the relevant protected grid vertices from the stream, rock exclusion or existing route, and pass its returned spec through normal authoring. The router has to prove the final spline's refined footprint clears those grid vertices. It may reject a terrain tile whose restrictions leave no safe alignment.

The scene stores the exact inputs, including the seed, so edits, undo, reload and replay all follow the same path. The base terrain outside the corridor stays with its existing owner. The first preset suppresses car-road furniture and decals while retaining grade-driven vegetation and gravel outside the travelled way.

## Geometry

Along the fitted spline, use metre-space chainage and signed distance across the trail. Add compact ( (1-t^2)^3 ) roller and dip profiles on suitable straights. The amplitude budget accounts for the base grade. An oblique dip feeds the roadside fall across the tread. The available tread width bounds how steeply the outer bank may rise. Turn curvature determines which side rises and how much straight-section relief gives way to the berm. Its effect fades near the route ends. The raised shoulder and cut/fill apron reconcile the feature with the source terrain.

The route is open singletrack. Explicit T-junctions require a conventional through corridor. Forest-floor bruising and erosion transport driven by wheel slip need their own persistent wear pass.

## Reproduction

```sh
cargo run --offline --locked -p foreplay-player --example causeway_bmx_replay -- /tmp/foreplay-causeway-bmx
```

This example exports a saved scene and reopens it through Foreplay's native player. It uses the existing Threadline bicycle model from Foreplay commit `40ae620` for a fixed-step ride. Its two loaded wheel patches are checked against the installed Rapier collider with a 1 mm tolerance. The fixture also exports the wheel trace and an offscreen view from the normal renderer. The acceptance steering follows the route with a lookahead target. An interactive Threadline session still needs a map-level binding from its player mode to the authored route.
