# Kotor Bay in Foreplay

Kotor Bay is the playable regional build around the Vrmac peninsula. The map has 2,666 mapped motor-road ways, 1,491 walking ways and 11,389 building outlines at metre scale. Start at the Sea Gate or choose a road stop anywhere from Tivat and Lepetane to Dobrota and Perast. The height model extends above the bay to 1,626 m and includes the Vrmac and Lovćen approaches. The earlier detailed passing encounter still launches from the separate Markov Rt project.

![Bay of Kotor regional map](geo/ATLAS.webp)

[Geographic source data, rebuild and verifier](geo/README.md) · [Markov Rt material fitting](../kotor-vrmac/MATERIALS.md)

## Run locally

The game starts from a plain checkout. The people of the town, the target range's guns and the photographed ground are local files that are not in git: without them the engine's own cars (Muslin, Chambray and the small bus Calico), yacht, player and asphalt take their place, the streets are empty and the range is closed.

To see it with the local files, mount the original RainGame GLBs and Graphene Andreas using the [pilot asset instructions](../kotor-vrmac/README.md). Mount all 24 original Meshy models with the script below. The mounts stay outside version control. The default root is `assets-local/kotor`. An existing installation can use `FP_KOTOR_ASSETS` and `FP_KOTOR_GEO`.

```sh
SUPRASURFER_DIR=/path/to/suprasurfer ./templates/kotor-bay/mount-meshy-cast.sh
SUPRASURFER_DIR=/path/to/suprasurfer FP_KOTOR_RANGE_ASSETS=/path/to/fernbank/props ./templates/kotor-bay/mount-polish-assets.sh
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo build --locked -p foreplay-showcase --bin kotor_bay
target/debug/kotor_bay
target/debug/kotor_bay --spawn markov-rt
target/debug/kotor_bay --spawn perast
```

Walk with WASD. Use **E** at a marked building entrance or its inside exit, **F** to enter or leave a stopped vehicle, and **V** to cycle eye, chase and low roadside views. In a car, use **W** for throttle, **S** for brake and reverse, **A/D** for steering and **Space** for the handbrake.

Launch stops include `old-town`, `citadel`, `mall`, `kotor-road`, `muo`, `prcanj`, `markov-rt`, `stoliv`, `lepetane`, `tivat`, `dobrota`, `ljuta`, `orahovac`, `perast`, `mountain` and `lovcen`.

### Explore by land, air and water

- Start at `--spawn perast-quay` or `--spawn kotor-marina` to board the original SupraSurfer yacht with **F**. Use **W/S** for throttle and reverse and **A/D** for helm. Slow down at Our Lady of the Rocks or St George, then use **F** to tie up and step ashore. The islands use mapped outlines. The St George access landing is authored for the game.
- **Shift** sprints, **Ctrl** crouches or slides, **Space** jumps, **X** dodges or vaults, **J** toggles the jetpack, **G** deploys the wingsuit then canopy, and **B** uses the existing SupraSurfer surfboard where conditions allow. Follow the Oxide prompts when taking off.
- `--spawn range` starts the unattended Fernbank target course. **1/3/5** select the imported range equipment, **RMB** aims, **LMB** fires and **R** reloads. The plates are the shared hinged practice targets and every character remains an original rig.
- `--spawn island-rocks` and `--spawn island-st-george` start at each island landing for direct art review.

## Review and finish the scene

- **Region.** The same cooked geometry supplies vehicle and walking surfaces. Regional road lanes have variable crossfall and shallow gutters. Wetness and standing water feed wheel contact. The existing Foreplay cars, damage, dynamic atmosphere, Neptune water queries, marine hulls, meshlets, Flora's grown Mediterranean trees and causal driving effects are wired into the level.
- **Old Town and the fort.** Follow mapped footways and stairs from the Old Town core toward San Giovanni. The fortification lines and shoreline footprints come from OpenStreetMap. Wall heights, landmark façades, roofs and steps use authored geometry. Target survey points include the Sea Gate, Kampana Tower, Cathedral of Saint Tryphon and gate-to-fort ascent. [UNESCO property maps](https://whc.unesco.org/en/list/125/maps/).
- **Interiors.** Enterable mapped thresholds lead to furnished stone houses, bars, hotel lobbies and a Kamelija-inspired retail gallery. Each category shares a room kit. Doors inside the kit connect rooms continuously. An entrance transition returns to the same street threshold. Rooftops, room plans and room furnishings are authored from the type of building. Kamelija's mall footprint is mapped. The authored gallery includes a bookshop and café. Houses and hotels include walkable bedrooms. Cars and the rest of the waterfront stay in the geographic level when an interior loads. [Kamelija operator guide](https://www.kamelija.me/en/shopping-center-camelija/).
- **Cast and traffic.** Graphene Andreas uses the existing Oxide player. All other people use the exact mounted SupraSurfer Meshy rigs. Residents idle at mapped street and furnished interior anchors. Foreplay's nearby traffic uses the original RainGame vehicles on a limited set of wider roads around the launch stop. The separate encounter provides the verified two-car passing behavior. Ferry ways remain in the geographic source set. The independently steered yachts use the existing Foreplay pontoon solver and Neptune water, with wakes emitted through the Gaussian causal field.
- **Accuracy.** The source snapshot records horizontal geometry and a 30 m Copernicus elevation surface. The road crown, bank, gutter, width where untagged, local grade, bridge heights, tunnel portals, façades and building heights where untagged are approximate. Fine surveys, authorized street and aerial photography, and entrance and floor height measurements remain the inputs for the landmark art pass. Geographic data attribution and distribution terms are in the [source notes](geo/README.md).
- **Performance.** Foreplay renders the entire cooked region in one scene. The static meshlet path culls geometry and the NPC loader bounds nearby original rigs. The high-detail stonework is concentrated at the Markov Rt bend and the four room kits. District streaming and fuller regional traffic remain future work.

## Source art and contact response

- The Markov Rt high-detail pass is documented in [the waterfront notes](art/markov-rt.md). The curtains, visual dressing, walls, balcony floors and stone trim are authored geometry. The nearby MatSynth stone channels and roads reuse the selected Poly Haven fit work from the film pass. See the [material notes](../kotor-vrmac/MATERIALS.md).
- The optional `assets-local/kotor/bay-materials` pack pairs the existing `rock_face_04` fit with `forrest_ground_01` optical channels from the local MatSynth forest-floor bake. Assemble it with the matching `diff`, `nor_gl` and `rough` 1024 PNGs. The renderer accepts the earlier `materials` pack when the bay pack is absent. The applied cards feed tire friction, support, shear, tint and water contact from the same rim position as the written road surfaces.
- The yacht is the exact mounted `assets/fleet/yacht.glb` from SupraSurfer, fitted as an 8.4 m in-game craft. Sergei's source art is [Yacht](https://sketchfab.com/3d-models/yacht-0dd451f295d049cea20c17d3ffa87ee3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The curvature, pontoon mount and game placement are Foreplay integrations.

## Production gates

| Area | Build target | Review |
| --- | --- | --- |
| Coast road and mountain roads | Use the regional lanes and measured cross-sections to cook Iguazu's road, drain, cut and camber surfaces. Preserve each OSM source ID and both sides of the road. Use the Markov Rt film as the close visual target. | Drive the full Kotor–Lepetane–Tivat route and the Kotor–Perast route at native metre scale. Measure wheel support and mirror clearance at the tight passes, including the occupied-pocket replay. |
| Old Town and churches | Use Tessera to fit limestone wall courses, stairs, window openings, capstones and quay fronts to the footprint and clearance records. Detail Sea Gate, Kampana Tower, St Tryphon, the citadel ascent and the Prčanj waterfront from authorized image sets. | Walk port to square to fortress without a spawn jump. Compare the grade, façades and bay sight lines to the reference positions. |
| Buildings and cast | Survey public entrances and public floor plans, expand the four authored interior kits and give important public rooms their own geometry. Use the original Meshy rigs for residents with the existing shared animation and scheduling systems. | Walk through each significant destination and return to the source door in both views. Validate crowd paths across thresholds and collision against furniture. |
| Regional performance | Group terrain, roads, landmark meshes and Flora by geographic tile. Use high-detail geometry and causal driving effects around the player and coarser terrain at ridge distance. Keep lightweight visual dressing out of collision and preserve MatSynth fit receipts. | Measure frame time, VRAM, load stalls and streaming during cockpit, walking and overlook runs on the target hardware. |

## Capture and verify

```sh
python3 templates/kotor-bay/geo/verify.py
target/debug/kotor_bay --verify-kotor-bay
target/debug/kotor --verify-kotor
target/debug/kotor_bay --spawn markov-rt --bench 30 --width 1120 --height 630
target/debug/kotor_bay --capture assets-local/kotor/region-review \
  --views bay,old-town,markov-rt,mountain,perast,inside-mall,inside-home,inside-bar,inside-hotel \
  --width 1120 --height 630
```

The review stills come from the actual Foreplay renderer. Interior stills warm the nearby original character models before rendering. Gameplay starts with background loading and keeps a bounded decoded cast cache.
