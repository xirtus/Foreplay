# Fernbank primitive and fallback audit

The release target in this inventory is **Foreplay Studio → New Project → Sandbox**
through `fpkit`, `Game.fpproject`, and `foreplay_showcase::launch::run_project`.
The source walk follows the clean project entry point through scene build,
gameplay, and rendering. It also identifies other Fernbank routes that can
produce a different result from the same-looking launch instructions. This is
an inventory of visible content families, generators, and fallback paths.
Exact loaded assets, instance counts, LODs, and runtime coverage need a receipt
from the specific build and route. [Sandbox template](../../templates/sandbox/template.fptemplate) · [Launch and selection](../../crates/foreplay-showcase/src/launch.rs) · [Scene assembly](../../crates/foreplay-showcase/src/scene.rs)

Use **required** for a provider or asset the current project intends to show.
Use **legacy** for a prior generator or asset pack retained for a named
comparison or for older projects. Keep simple collision volumes, far LODs, and
GPU binding placeholders when they serve their intended job. Audit visible
silhouettes, surface agreement, and provenance before treating a primitive as
a defect.

## What to keep and what to choose

Keep the authored K10 and Kotor drivetrain, the island's current route
layout and Mediterranean town geometry, Neptune ocean and falls, and the
working Sisko and Oxide gameplay. Keep the current collision approximations,
far LODs, terrain-backed dirt and ford, and high-quality material scans where
they pass the same route and appearance checks.

Keep Fernbank's current meadow grass and wildflowers as the ground-cover
baseline. The sandbox draws per-blade tufts, animated trampling, and its
own wildflower meshes through the cover field and streaming renderer.
Use the meadow, verge, and forest-edge cameras to compare future foliage
changes. Flora's tree and placed-fern upgrades leave the separate grass
and flower system in place. [Ground cover](../../crates/foreplay-showcase/src/grassfield.rs) · [Reference cameras](../../crates/foreplay-showcase/src/views.rs)

The player and resident art needs an approved portable character pack.
Choose whether the hero should retain Andreas's appearance in a Persona
remaster or become a new character. The secondary fleet and equipment need
approved production assets for their own roles. The K10 is already the
default, and the Lincoln is the existing candidate for paved driving.
Choose a different island or map presentation only if the game's design
calls for it. The generated map can already use the existing layout.

RainGame's authored low-poly fleet, lamps, and boats are candidates for
traffic and harbour upgrades. Fit them to the existing lanes, anchors,
articulation and interaction volumes before setting them as defaults.
Keep the complete K10 rig for the player vehicle. Use linked assets with
explicit source revisions for the secondary fleet and harbour kit.

## Default composition and remaining upgrades

| Priority | Family and actual implementation | Upgrade and acceptance gate |
| --- | --- | --- |
| P0 | **Default vehicle.** The default sandbox bundles the authored K10 with named mechanical GLB groups and adapts its solid axles and spring/damper calculations to the shared `Vehicle` integrator. The old `Garage::spawn_island` could miss the external vehicle pack and silently select `Garage::spawn_procedural`, including the Outlander. `park_offroader` and the car, crawl, and ford spawn branches can each choose a body independently. Traffic and incidental parked cars have their own choices. Lincoln Mark III and the native Causeway K10 review remain separate implementations. | Require the authored K10 identity for the default driving slot and use it for the nominated crawl/ford route. Assert its local asset hash, four wheel hardpoints, moving axle/shock/leaf groups, spring-load and suspension-travel receipt, and Kotor shift results. Keep the Outlander only in a named legacy test or a declared secondary traffic role. Verify the player is actually in the selected truck by asset ID as well as HUD and camera. [Garage and legacy fallback](../../crates/foreplay-showcase/src/play/drive.rs) · [Spawn selection](../../crates/foreplay-showcase/src/play/game.rs) · [Shared vehicle rig](../../crates/foreplay-gameplay/src/vehicle/mod.rs) |
| P0 | **Roads and foot support.** Causeway rebuilds asphalt and cobbled lanes from the existing island centre lines and shares its draw triangles with support. The stone bridge deck and approaches also use shared triangles. Dirt and the ford use carved terrain. Harbour planks, crawl trail and plaza surfaces still have separate paths. The character has a historical `FootGround` / `RoadIndex` path that also reads `Layout.roads`, even when `IslandWorld` has a selected support provider. The sandbox uses the shared Causeway support query for foot placement when Causeway is active. | Cook one dataset per surface layer from Causeway and the terrain bake. Render it and query it for tyres, navigation, root and foot IK, props, and water. Replay dry, wet and submerged passes. Probe road interior and shoulder, bridge overlap, deck, kerb, stairs, ford, and the seam back to terrain. Assert the active draw/support IDs and compare edge and centre contact heights. [Causeway adapter](../../crates/foreplay-showcase/src/sandbox_systems.rs) · [Road ribbon and inland water](../../crates/foreplay-showcase/src/scene.rs) · [Support and surfaces](../../crates/foreplay-showcase/src/play/world.rs) · [Foot IK road index](../../crates/foreplay-showcase/src/play/hero/ground.rs) |
| P0 | **World map and landform.** `Layout::new` still builds the island from analytic height, coast and noise, painted masks, and hard-coded town/harbour/tunnel roads, lake/falls/river, ford and crawl routes. The project launcher can export the current scene as a top-down PNG and a JSON map of routes, landmarks, and Causeway support metadata. The old standalone preview remains available. Live driving and NPCs still maintain separate graphs. | Resolve one versioned world recipe/bake and derive the terrain, gameplay graph and map layers from it. Keep the top-down PNG as a regenerable debug product. Establish waypoint/feature IDs and seed, scene and support revisions in the map. Check that the player marker, road edges, bridge, falls and town align to visible coordinates and paths on the same project build. [Layout and carving](../../crates/foreplay-showcase/src/layout.rs) · [Map generator](../../crates/foreplay-showcase/src/bin/island_map.rs) · [Map layers](../../crates/foreplay-showcase/src/mapview.rs) · [Traffic graph](../../crates/foreplay-showcase/src/play/traffic.rs) · [NPC navigation](../../crates/foreplay-showcase/src/play/rpg/nav.rs) |
| P0 | **Broadleaf foliage and trees.** Flora replaces the three broadleaf and two Scots pine prototypes in place. Placements, island masks, GPU rendering, and the old atlas remain. Legacy `make_prototypes` still builds palms, firs, stone pines, cypresses, and olives. The knockable palm and street-lamp layer extracts and simulates those existing mesh sets separately. | Push the Flora recipe and asset contract through each required biome, preserving the Mediterranean palette, local silhouettes and original art. Use dense and open variants, crowns, trunks, bark/leaf shading, seasonal controls, stable ground contact/colliders and LOD transition budgets. Audit the harbour, orchard, dense forest and exposed cliff in stills and moving shots. Scope a species gap explicitly when the selected Flora library lacks a matching plant. [Flora adapter](../../crates/foreplay-showcase/src/sandbox_systems.rs) · [Full prototype set](../../crates/foreplay-showcase/src/vegetation.rs) · [Knockable flora](../../crates/foreplay-showcase/src/play/flora.rs) |
| P0 | **Understory, grass, littoral vegetation and clutter.** Flora replaces the two placed land-fern prototypes. Legacy sets include shrubs (green/olive, bougainvillea and hibiscus), broad-leaf plants, grass tufts, beach grass, seagrass, kelp and cliff vines. `grassfield` independently builds cover/trample and GPU tuft, fern, wildflower and pebble meshes. `foliage_atlas` paints the shared card images. `GRASS_OFF` and `GC_OFF` change visible paths. | Assign Flora to living species and groundcover recipes and the ground/material provider to litter and pebbles. Keep an LOD budget and deliberate cards where useful. Prevent double scatter across the two generators, verify no plants in travel lanes and no floating grass, and compare close-up silhouettes, distant cover, wind, trampling and fade. Capture with overrides absent, and record the overrides for comparison runs. [Card atlas and placement](../../crates/foreplay-showcase/src/vegetation.rs) · [Grass and trample](../../crates/foreplay-showcase/src/grassfield.rs) · [Renderer selection](../../crates/foreplay-showcase/src/render.rs) |
| P1 | **Boulders, cliffs, cave mouths and seabed.** RockForge is selected by default and supplies seven boulder families inside their existing envelopes. Pebble prototypes, basalt columns, sea stacks, cliff bands/displacement, cascade boulders/lips, and the marine reef-rock generator remain separate. The visible tunnel, bunker and underwater facilities are generated structures; optional RockForge does not make terrain-bound CaveForge passages on this route. | Use RockForge for coherent cliff, boulder, talus and mineral palettes, with CaveForge/SDF chunks for planned traversable passages. Reuse stone IDs to drive support, wetness and rendering, and verify overhangs, portal collision, cliff-to-ground seams, visible material scale, and performance. Keep approved bench, ford and cliff routes to measure clearance against the replaced shapes. [RockForge adapter](../../crates/foreplay-showcase/src/sandbox_systems.rs) · [Cliff](../../crates/foreplay-showcase/src/cliff.rs) · [Cascade](../../crates/foreplay-showcase/src/cascade.rs) · [Sea stacks and basalt sets](../../crates/foreplay-showcase/src/vegetation.rs) · [Reef and tunnel](../../crates/foreplay-showcase/src/marine.rs) |
| P1 | **Ground, masonry and architectural surfaces.** `groundtex` builds grass, dirt, sand, and paving layers and combines procedural and bundled reference scans. `walltex` generates plaster, rubble and masonry. `rocktex` derives weathering and normal/packed channels from bundled scans. `shaders/scene.wgsl` supplies many procedural material looks. The existing material provenance and good scans are reusable. | Bake matched MatSynth materials for biome, geology, paving and architecture using the selected terrain fields. Record scale, albedo/normal/roughness and provenance, and verify macro-to-detail transitions and wetness in the actual renderer. Keep one responsible provider per layer and prevent a texture path from silently taking over. [Ground textures](../../crates/foreplay-showcase/src/groundtex.rs) · [Wall textures](../../crates/foreplay-showcase/src/walltex.rs) · [Rock textures](../../crates/foreplay-showcase/src/rocktex.rs) · [Bundled attribution](../../templates/coastal-materials/attribution.json) |
| P1 | **Town, plaza and harbour.** Houses, church, walls, gates, roof tiles, stairs/lanes, boardwalks, piers, ferry/harbour details, lamps, stalls, signs and street furniture are procedural scene families. Many are developed art rather than placeholder cubes. Their meshes, navigation, and collision footprints still come from several builders. | Keep approved geometry and Mediterranean character. Version the kit behind the generators, and flag thin or simplistic variants by stable family ID instead of replacing a whole neighbourhood indiscriminately. Validate building footprint, occlusion, approach, foot collisions, roof and paving materials, and an uninterrupted town-to-harbour walk. [Town, plaza, church and walls](../../crates/foreplay-showcase/src/town.rs) · [Harbour and structures](../../crates/foreplay-showcase/src/harbor.rs) · [Roof tiles](../../crates/foreplay-showcase/src/rooftile.rs) · [Layout](../../crates/foreplay-showcase/src/layout.rs) |
| P1 | **Props and interactions.** Legacy dynamic smash classes are cone, barrel, bin, crate, fence, lamp post, shrub and stall. The procedural props carry their own collision and break-away pieces, along with knockable palms/lamps outside that system. Pickups, surfboards, skateboard, parachute and wingsuit membranes have generated families separate from their gameplay. | Replace approved player-visible meshes and materials while retaining current interaction dimensions, release pivots, collision, pickup IDs and state transitions. Keep lightweight debris/contact approximations when validated. Check intact, interacted, broken and distance-LOD versions as appropriate. [Prop classes](../../crates/foreplay-showcase/src/play/smash.rs) · [Knockable scenery](../../crates/foreplay-showcase/src/play/flora.rs) · [Pickups](../../crates/foreplay-showcase/src/play/rpg/pickups.rs) · [Boards and gear](../../crates/foreplay-showcase/src/play/hero/props.rs) · [Skate system](../../crates/foreplay-showcase/src/play/skate.rs) |
| P1 | **Player, residents, crowds and animation.** `Hero::andreas`, the model/clip loader, and local asset availability determine the visible player body. The generated SDF body is a fallback. `Rpg::with_config` tries the imported roster and has an SDF stand-in. Ambient walkers have separate bodies and pose LODs. The procedural control rig remains active independently of whether it skins the visible model. Several motion modes blend baked clips and procedural posing. | Adopt approved Persona character and clothing assets and a versioned motion set. Validate visible body and retarget source separately. Verify face, skin, hands, wardrobe, first/third person, floor and seat contact, locomotion, swimming, traversal and ragdoll silhouettes. Keep the procedural skeleton/IK when it supports the production mesh. Audit every required roster slot from a clean install with no external mounts. [Hero](../../crates/foreplay-showcase/src/play/hero.rs) · [Model and clip choices](../../crates/foreplay-showcase/src/play/models/mod.rs) · [Roster fallback](../../crates/foreplay-showcase/src/play/rpg.rs) · [Crowd](../../crates/foreplay-showcase/src/play/crowd.rs) · [Motion layering](../../crates/foreplay-showcase/src/play/hero/motion.rs) |
| P1 | **Water, shoreline and marine life.** The active Showcase has working Neptune ocean and falls pathways. Portal and tunnel/coral geometry, underwater fish and plant families, boats (speedboat and sailboat variants), and buoys are generated by `marine::build`. The island still assembles inland lake/pool/river ribbon meshes and its own gameplay queries; selection of a boat visual or enabling Neptune alone does not prove all support interactions are unified. | Keep the verified Neptune path and unify surface/depth/flow sampling with boats, wading, vehicles and wetness. Review marine silhouette, seabed/reef material, contact foam and shoreline detail. Verify the same lake, pool, waterfall and coast route in play and in the map. [Ocean](../../crates/foreplay-showcase/src/ocean.rs) · [Falls](../../crates/foreplay-showcase/src/falls_fx.rs) · [Inland water assembly](../../crates/foreplay-showcase/src/scene.rs) · [Marine families](../../crates/foreplay-showcase/src/marine.rs) |
| P2 | **Lighting, weather, FX, audio and HUD.** Renderer options can change visibility buffers, shader overrides, grass and post-processing. Showcase has its own weather, rain and lighting presets, procedural audio, CAUSAL field/ground-stamp overlays and HUD atlas. These are working systems with separate policies and diagnostics. The HUD layer is not a live map. Internal dummy depth textures are GPU binding resources. | Record the active graphics path, shaders, weather/clock seed, quality flags and audio/overlays in the capture. Upgrade preset/content quality and presentation where review shows a gap. Verify rendering, effects, and asset selection on their own merits so an attractive alternate profile cannot serve as evidence for a different default. [Renderer](../../crates/foreplay-showcase/src/render.rs) · [Weather](../../crates/foreplay-showcase/src/play/weather.rs) · [Weather FX](../../crates/foreplay-showcase/src/play/weather_fx.rs) · [Audio](../../crates/foreplay-showcase/src/play/audio.rs) · [Causal overlays](../../crates/foreplay-showcase/src/play/causal.rs) · [HUD](../../crates/foreplay-showcase/src/play/hud.rs) |
| P2 | **Secondary character, arena and equipment art.** Legacy generated meshes and optional local imports coexist in the Showcase combat/art modules. A selector such as Sisko can enable a verified gameplay path while equipment, character, and arena visuals continue to come from the current host. The renderer consumes several optional mounts. | Carry production art identity, sockets, animations, and display state into the selected project. Check asset provenance and compare visible imported and fallback families by ID. Keep licensed and source-faithful research mounts outside production receipts. [Art loaders](../../crates/foreplay-showcase/src/play/combat/models.rs) · [Generated meshes](../../crates/foreplay-showcase/src/play/combat/meshes.rs) · [Local asset manifest](../../crates/foreplay-showcase/assets-manifest.md) |

## Which Fernbank are we opening?

- **Generated project and Showcase.** Use the named Sandbox template and
  `Game.fpproject`. The same Showcase crate has `suprasurfer_island` and
  `island_map` tools. The direct Showcase player uses the stock providers.
  Export the live map with `--export-map island.png` or use
  `island_map --project Game.fpproject island.png`. Record the actual project
  and entry point for every release comparison. [Sandbox usage](../MAKING_A_GAME.md) · [Showcase launch](../../crates/foreplay-showcase/src/launch.rs)
- **Native `fernbank_island` and Causeway showcase.** Different player
  modules cover native terrain, the Causeway coast routes, and separately
  authored driving trials. The native K10703 launcher and original
  K10/Mark III source and captures are comparison evidence. A shared model
  name does not establish suspension or road agreement across hosts.
  The native source entry point in its own checkout is
  `crates/foreplay-player/src/bin/fernbank_island.rs`.
- **`foreplay-player --fernbank`, Oxide, Rainline and scene templates.**
  These entry points have their own scene/profile/asset loaders. Native
  Fernbank and Oxide are useful systems and scene references, and Rainline
  carries road, cave, flora and weather trials. On the active development
  checkout the harness also has an editable Coastal Temple Island
  `project.foreplay` starter. Resolve the requested project format and
  runner before copying content. This audit does not certify the complete
  fallback set in those separate runtimes. [Player launcher](../../crates/foreplay-player/src/main.rs) · [Fernbank project track](../ports/fernbank/README.md)

## Make accidental legacy substitutions visible

Run the following from a generated Sandbox to inspect the startup scene
without a GPU window. Use the same flags on a scripted capture to retain that
run's startup report and map.

```sh
cargo run -- --asset-receipt loaded-assets.json --export-map island.png
```

The project map records selected revisions. The asset report identifies
the project manifest, loaded vehicle and rig, player body, instanced meshes
and their providers, road and bridge support, and asset or graphics
overrides. The launcher requires the approved K10 for the default driving
slot, populated Flora and RockForge prototypes when selected, and active
Causeway support when selected. Asynchronous resident assets and the assets
created inside the renderer need their own receipts.

1. Extend the existing project map and catalog with stable provider and
   required asset slot IDs. Each required slot needs origin, model or recipe
   revision, content digest, applicable license/provenance, and the revision
   of the adapter that consumes it. Keep intentional legacy choices named in
   a separate review profile. A broad plugin name or Cargo dependency alone
   cannot identify the active asset. [Project map](../../crates/foreplay-kit/src/project.rs) · [Template assembly](../../crates/foreplay-kit/src/scaffold.rs) · [Catalog guidance](../MAKING_A_GAME.md)
2. Expand the startup receipt to identify resident bodies after loading,
   renderer-owned materials and ground cover, and any additional required
   slot still using a legacy path.
   Record declared and actual selections, source hashes, active overrides,
   and the reason for each substitution. A required production slot with an
   absent or different identity should fail the release/verification check.
   Permissive previews should report their substitutions in the launcher or HUD.
3. Keep paired checks in the same generated project and clean-room asset
   state. Run the stock project without machine-local packs, another run
   with a deliberately missing required asset, and a separate named legacy
   run. Assert actual IDs alongside screenshots. Cover K10 enter/shift
   and articulation, a Causeway support/foot test, woodland and coast,
   bunker/cave and cliff, a harbour/town walk, and a map alignment check.
   The stock project may include intentional approximation tiers. Keep them
   explicitly listed so performance controls and test-only primitives remain usable.
4. Have the starter and its generated agent guide direct launch and capture
   commands through the versioned project. Flag generic direct launches,
   stale capture folders and local asset overrides in published receipts.
   Continue to diff project selections when moving a game, and add an
   actual-provider diff so a matching dependency list cannot hide an asset
   regression. Keep older examples available through an explicit selection.
