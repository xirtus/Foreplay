# RockForge cave field guide

The native cave traverse links a Causeway approach, a natural RockForge floor, an underground terrain seam and a fork with an optional chamber. Three authored fixtures use this journey to compare rock structure, silhouette and material under the same traversal test. The five family designs below describe the broader toolkit. [Cavewright design](procedural-cave-tool-plan.md) · [RockForge build plan](rockforge-build-plan.md)

## Cave families

| Family | Wall and ceiling geometry | Floor and approach | Existing RockForge studies to reuse |
| --- | --- | --- | --- |
| **Bedded limestone and karst** | Long shallow bedding ledges interrupted by cross joints. Widen two intersecting passages into an irregular chamber and let a narrower vertical incision continue along a joint. Concentrate flowstone and paired dripstone on a few connected seep paths. | A gravel approach thins onto rounded bedrock. Fine sediment collects in sheltered dips. A lower, wet channel stays below the dry walking shelf. | Limestone cliff face, Limestone ledge, Karst cave and Narrow rock window. Use the shelf study to shape the walkable beds and the window study to frame a reveal. [Mammoth Cave formation](https://www.nps.gov/maca/learn/nature/how-mammoth-cave-formed.htm) · [USGS karst aquifers](https://www.usgs.gov/mission-areas/water-resources/science/karst-aquifers) · [NPS speleothems](https://www.nps.gov/subjects/caves/speleothems.htm) |
| **Basalt lava tube** | A long downhill conduit with dark, continuous basalt lining and occasional side benches. Break the roof once at a skylight and place angular breakdown below it. Reserve columnar pieces for exposed joints near the collapse. | An approach skirts the breakdown and meets a stable lava shelf. A lower channel and bench preserve the direction of the old flow. | Basalt fracture group for breakdown and Leaning basalt column for exposed joint faces. A continuous tube lining and benches are distinct authoring work. [NPS lava tubes](https://www.nps.gov/subjects/caves/lava-caves-or-tubes.htm) · [Lava Beds geologic inventory](https://irma.nps.gov/DataStore/FileSource/Get/2209459?filename=labe_gri_rpt_view.pdf#page=33) |
| **Talus and joint-slot cave** | Start with a narrow fracture gully. Bridge it with a few large interlocked boulders and leave irregular pockets between them. Let daylight leak through one high gap, with the walking route under a visibly supported span. | Broken rock and fines fill low pockets. The walkable route alternates between exposed host rock and larger settled blocks. | Broken talus outcrop, Raked cleavage slabs, Crown of jointed shards and Fresh granite split. A collision-aware block placement pass is required for a true inter-block cave. [Pinnacles talus caves](https://www.nps.gov/pinn/learn/nature/cave.htm) |
| **Littoral cave and rock arch** | Run an opening inland along one weak bed or fracture. Keep the strongest erosion in a common water-level band, with a narrow upper rib and a chamber wider at the mouth. A second opening can turn the cave into a sea arch. | Use a cobble pocket at the outer mouth, then a sloping bedrock bench. Place the playable trail above the wet bench and read the waterline from the stain and rounded stone. | Low sandstone shelf, Sandstone corner block, River shingle patch and Tilted sandstone bridge. A static waterline can establish the look. Changing tides and wave forces require their own water and traversal checks. [NPS sea caves](https://www.nps.gov/subjects/caves/sea-or-littoral-caves.htm) |
| **Engineered passage into a natural chamber** | Keep the first passage legible as a deliberate cut. Expose the same tilted limestone beds through the portal and through the rough chamber it meets. An engineered wall can end at a rock joint instead of at a uniform plane. | Causeway owns the built grade, tread, shoulder and any drainage. A short apron thins into the natural bedrock shelf and conveys the handoff before the first branch. | Staggered joint wall for built stone cues, Weathered limestone cube for broken corner blocks, and Limestone cliff face for the host. [Causeway road library](https://github.com/xirtus/Causeway) · [Oregon Caves formation guide](https://www.nps.gov/orca/learn/nature/cave-karst-systems.htm) |

The named studies establish geometry, scale and material direction. Future family work includes continuous lava-flow lining, mechanically supported talus spans, tidal abrasion and engineered lining. A limestone mineral chamber can use verified host-appropriate deposits, with calcite growth concentrated beneath seep paths. [RockForge Field Lab catalog](../../crates/foreplay-player/examples/rockforge_lab/catalog.rs) · [NPS speleothems](https://www.nps.gov/subjects/caves/speleothems.htm)

## Native traverse fixtures

| Fixture | Authored geology and dressing | Causeway approach |
| --- | --- | --- |
| **Limestone karst** | Dissolution, pale beds and the widest branch chamber of the three. Layered portal pieces carry the bedding outside. | Rutted dirt and a cliff-terrace spur |
| **Basalt tube** | A wider, rounder dark passage, a low shelf profile and angular portal fragments. | Rutted dirt and a cliff-terrace spur |
| **Sandstone joint shelter** | A tighter, drier passage with shallow ledges, a raked sandstone buttress and a local oxidation accent. The shape explores joint control from the family studies. | Rutted dirt and a cliff-terrace spur |

Each fixture uses a continuous ridge sampled on two aligned terrain grids. The stable route beats are the Causeway entry, the terminal apron, the portal, the underground seam, the fork, the branch reveal and the daylight exit. The main path and branch share one cave recipe. An additional short sweep broadens the chamber so the player can turn around. The branch regeneration retains its join to the main route and changes the far end. Use the authored constants in the fixture as the position and camera reference. [Native fixture recipes](../../crates/foreplay-player/examples/rockforge_cave_walk/fixture.rs)

Daylight frames both portals, warm raking light brings out bedding across the route, and a cooler local light makes the side chamber readable as an opening. Local Gaussian attribute splats add moisture and oxidation to the cave surface. Procedural RockForge blocks dress the portals outside the walking envelope. A future hero pass can carry individual beds through the fork, root breakdown in floor pockets and direct wet sheen along a believable seep path. Calcite deposits, a recessed wet bench and a pool would need dedicated geometry or hydrology. [RockForge materials and weathering](rockforge-build-plan.md) · [Jewel Cave formations](https://www.nps.gov/jeca/formations-of-jewel-cave.htm)

## Surface handoff and tile ownership

1. Causeway cooks the approach grade, tread and terminal shoulders into the west tile. The recipe leaves a short stretch of exposed terrain before the portal to keep the void clear of the protected road footprint. The road mask supplies the tread-to-verge transition and the exposed cave shell takes its rock material from the bound recipe. The accepted support triangles supply the walking surface. [Causeway integration](../../crates/foreplay-terrain/src/roads.rs) · [Player terrain support](../../crates/foreplay-player/src/runtime/road_surface.rs)
2. RockForge resolves the protected passage footprint over adjacent accepted tiles. The shared cook validates grid alignment and matching surface seam segments, welds the support geometry, cuts the void once and partitions the carved triangles back to their source tiles. Both tiles share the passage shape and world-space geology. Road, crossing and authored terrain protections apply to surface openings. [Tile grouping](../../crates/foreplay-terrain/src/rockforge/cave_groups.rs) · [Shared cave carve](../../crates/foreplay-terrain/src/rockforge/bound_cave.rs)
3. The player's normal scene load attaches the resulting tile geometry to the draw and Rapier support paths. A road-bearing tile can use the road node ID for the whole tile's collider, including its natural cave floor. The editor uses the same tile grouping and carve for preview and committed terrain. It saves the cave association in Foreplay IR through an undoable editor command. [Player terrain support](../../crates/foreplay-player/src/runtime/road_surface.rs) · [Editor cave authoring](../../crates/foreplay-editor/src/tabs/rock_cave.rs)

## Regeneration checks

The native example builds the same seeded scene twice and compares the serialized IR. It also creates a branch-edited scene and checks that both terrain inputs and the Causeway node retain their authored data. It reloads the original and edited scenes through the normal player runtime and drives the actual capsule and movement solver. The test requires the capsule to cross the seam, reach the chamber, return to the fork, exit and retrace the through route. Ray probes check the approach, both sides of the seam, and the floor and ceiling of the enclosed branch chamber. Acceptance requires the branch floor to move while approach height stays stable. The edit is localized to the far branch in the recipe. Verification reloads the scene and recooks the full affected tile group. [Native verification example](../../crates/foreplay-player/examples/rockforge_cave_walk.rs)

```sh
cargo run --locked -p foreplay-player --example rockforge_cave_walk -- output/rockforge-cave-walk --capture
```

The example writes authored and regenerated Foreplay scenes and a traversal receipt. With `--capture` it also requests four hardware-rendered viewpoints for each regenerated cave and builds an HTML gallery. Those views cover the Causeway approach, the underground seam, the branch chamber and the exit. The images are the visual review surfaces for grade continuity, silhouette, bedding, contact, lighting and route legibility. [Native verification example](../../crates/foreplay-player/examples/rockforge_cave_walk.rs)

Future acceptance for incremental regeneration should compare canonical mesh and seam digests, confirm support geometry is identical outside the edited area, preserve unaffected route anchors, and report recook time and scope. Add negative tests that introduce a floor gap, a seam cap and a blocked branch, then check that each breaks the appropriate route assertion. Evaluate local recook and in-place player support separately from the current scene reload. [Standalone chunk-seam controller tests](../../crates/foreplay-player/tests/rockforge_world.rs)

## Terrain relief and native walking

The route now includes a Causeway dirt spur along the western cliff bench. It has a gradual climb, low rollers and rutted dirt tread. The exposed ridge is built from steep beds, joint cuts and eroded ground on one continuous height function. The limestone walls use stronger bedding and dissolution, basalt has a rounder profile and joint pockets, and sandstone favors stepped beds and seams. A relief value on the rock structure controls recess depth. The carved surface and collision share the visible ledges, and fine grain and cracks are evaluated by MatSynth without a texture atlas. The passage carve limits tessellation to the swept footprint.

To walk the regenerated scenes in one native Player window, generate them with the capture command above, then run:

```sh
cargo run --locked -p foreplay-player --bin foreplay-player -- \
  --walk-scene output/rockforge-cave-walk/limestone-karst/regenerated.fscn \
  --walk-scene output/rockforge-cave-walk/basalt-tube/regenerated.fscn \
  --walk-scene output/rockforge-cave-walk/sandstone-slot/regenerated.fscn
```

Click inside to look with the mouse. Use WASD or the arrow keys to walk and hold Shift to hurry. Press 1, 2 or 3 to switch caves. R reloads the selected scene and regenerates its terrain and collision. Esc releases the mouse, and a second Esc closes the window. The terrace trail branches left from the approach. The underground chamber branches right just beyond the tile seam.

### Natural and carved profiles

The natural profile keeps the same protected route and adds asymmetric recesses that vary along the wall and lean into the vault. A bounded blend rounds the junction between overlapping passages above the tread. Upward-facing pockets use Causeway's ground material in addition to bedrock, with gravel in limestone and basalt and dirt on the sandstone floor. The pocket field varies the deposits over the route and preserves exposed bedrock between them. Limestone opens into broader scallops, basalt keeps a more continuous roof, and sandstone retains prominent bedding. Disable **Natural passage profile** to get the carved section for deliberately cut tunnels. Run the example with `--primitive` to generate the carved comparison from the same route and recipe.

The supplied photo references suggest three distinct art targets. The dark tunnel emphasizes fractured wall pockets and coarse gravel underfoot. The ochre chamber emphasizes a continuous arch with quiet stretches of bedrock and sediment at the margins. The ribbed slot emphasizes a pinched silhouette and continuous directional bands. These are visual references for the basalt, limestone and sandstone studies respectively. Each needs a different balance of contour, surface relief, floor deposits and light.

### Reference studies

Generate a separate comparison set with `cargo run --locked -p foreplay-player --example rockforge_cave_walk -- output/rockforge-cave-studies --studies --capture`. The original Natural Caves route and authored scenes are still the default. The studies use the same tile and regeneration checks with separate routes and rock recipes.

| Player key | Study | Traversal profile |
| --- | --- | --- |
| 1 | Dark Fractured Gravel Tunnel | A low basalt bend with anchored fracture plates, diffuse cool light and loose gravel along the tread. |
| 2 | Ochre Limestone Chamber | A broad side room with shallow arching, warm iron-oxide deposits, and pale limestone breakdown. |
| 3 | Ribbed Sandstone Slot | A pinched tread below a high asymmetric vault, steep bedding and cool reflected light over a sandy floor. |

Launch the regenerated study scenes in the order above using repeated `--walk-scene` arguments. Switch with **1–3** and press **R** to recook the selected scene. The gallery puts the view that best shows each study's shape first.

### Close-detail comparison

Add `--details` to the study command to generate the close-detail edition while preserving the original study recipes. **Beds and joint depth** controls the recesses in the carved support. In the slot, a shared world-space fold drives broad ribs in the geometry and fine laminae in MatSynth. In the basalt, intersecting joint fields drive broken faces and a raking light reveals them.

**Embedded rock density** seeds fracture and gravel clusters onto the committed terrain triangles. A cluster places one larger piece and re-probes the surface for its smaller neighbours. Broad pieces require several supporting contacts and fit their buried part to the local face. The sampler builds up the two portal rims, spreads chips through the pockets and floor margins, and uses short protrusions overhead. Rendered debris uses a bounded batch of low-resolution stamps. The carved bedrock supplies the walking collider and keeps the protected route clear.

The six-scene native comparison uses **1–3** for close-detail basalt, ochre and slot, and **4–6** for the same three originals. **R** recooks the selected scene. The close-up and portal captures record the contacts at player height.

### Entrance ledges and sharper ribs

Use `--studies --details --connected --capture` for the ledge pass. **Entrance ledge scale** extends adjacent profiles from actual terrain contacts. Each ledge runs downhill from the cliff face before thinning into chips and gravel near the tread. The profiles break across gaps in the support. The same bounded dressing draw holds the ledges and chips, and the accepted terrain keeps its role as the walking collider.

**Bedding rib definition** tightens the folded horizons in the slot. It shapes the broad recess in the carved rock and emphasizes the shoulder and seam in MatSynth. The material filters the finer seams with distance.

To compare both versions in one native Player window, load the regenerated ledge pass as scenes **1–3** and the corresponding Close Detail scenes as **4–6**. Press **R** to recook the selected cave.
