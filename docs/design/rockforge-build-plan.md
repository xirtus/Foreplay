# RockForge build plan

**Status** · Build plan and implementation guide. The rollout includes native authoring, terrain and cave cooks, rock-driven water obstacles, and portable export. Performance budgets below are targets unless accompanied by a measured result.

RockForge should let an artist make a palm-sized cobble, a grounded boulder cluster, a mountain ridge, a traversable cave, or a cut diamond from the same authoring tool. The artist controls **how the shape formed, what happened to it afterward, and how its surface and interior respond to light.** A change to rainfall should preserve the underlying bedding orientation. A change to polish should preserve the cut. A change to a river boulder should update how water moves around it.

Start in **Polyamour and the Foreplay editor**. The first release is a seeded rock workbench that produces five recognizable forms under neutral material, with live shape and weathering controls, MatSynth bindings, and a grounded cluster preview. Use Three.js as a lightweight review surface for the same cooked assets. Reuse Foreplay's baked Polyamour web path for geometry or load the exported GLB for material review. A browser authoring worker can reuse the Rust cooker through WASM if browser editing is needed. [Existing Three.js adapter](../../crates/foreplay-threejs/src/parametric_polyamour.rs)

## Starting point

| In the checkout | Work to do |
| --- | --- |
| RockForge already has five archetypes, half-space cleavage, anisotropic Voronoi fracture, differential strata, and a boulder–talus–scree–pebble cascade with terrain skirts. The object mesher projects a welded cube-sphere onto one sampled surface per ray. | Keep it for bounded forms where the field supports this assumption. Detect missing surface brackets and degenerate shards. Use a volumetric extractor where a ray can cross multiple relevant boundaries, as in arches and tunnels. [Core generator](../../crates/foreplay-core/src/rock_forge.rs) |
| Polyamour's `RockForgeSop` passes through archetype, size, subdivisions, seed, and a fracture toggle. The viewport recognizes RockForge nodes but uses fixed preview dimensions and packs mineral and moisture into UVs. | Route both through the full recipe. Preserve named masks and real UVs. In the first fracture fixture, verify that the SOP applies each piece's local-to-assembly offset and declares the primitive piece ID attribute before writing it. [SOP cook](../../crates/foreplay-polyamour/src/sop_dag.rs) · [Viewport path](../../crates/foreplay-editor/src/tabs/viewport_3d.rs) |
| Road shoulder stones use the compatibility `WeatheredRock` API. Terrain has a strata stack and local recipe cook. Cave Surface Nets and dirty-brick scheduling already exist. | Compare a budgeted RockForge shoulder against the current road fixture. Share strata sampling across terrain and outcrops. Feed cave clearance into the existing extractor and scheduler. [Road stones](../../crates/foreplay-player/src/runtime/road_visuals.rs) · [Terrain strata](../../crates/foreplay-terrain/src/cliffs.rs) · [Cave extraction](../../crates/foreplay-core/src/sdf_caves.rs) |
| MatSynth has a material evaluation path, a UV print path, and Gaussian surface relief. Foreplay also has a Neptune integration and a bounded Gaussian water-caustics reference. | Bind RockForge masks to MatSynth materials. Establish a rock-to-water obstacle contract and a reproducible optics comparison before adding Gaussian treatments to shipping assets. [MatSynth](../../crates/foreplay-render/src/rays_house/causal_matsynth.rs) · [Neptune integration](../../crates/foreplay-player/src/road_neptune.rs) · [Caustics reference](../../crates/foreplay-render/src/water/gaussian_caustics.rs) |

## Authoring controls and data

Add a versioned `RockRecipe` in `foreplay-ir`, following the typed terrain recipe binding. Use metres, degrees, and named normalized controls. Store an explicit world-space geology frame for shared formations and a local frame for loose assets. Keep preset versions and resolved overrides in the recipe so an updated library cannot silently change a saved scene. Migrate existing SOP and viewport forms through compatibility adapters. Reuse the same compiler in `foreplay-core`, the same graph inputs in Polyamour, and revision-checked `EditorCommand` operations for editor, scripts, and harness edits. Persist recipe, placement locks, and overrides. Meshes, masks, colliders, and previews are derived outputs. Keep the schema and cook in MPL runtime crates with authoring and web export on the existing tooling side of the license boundary. [Terrain recipe binding](../../crates/foreplay-ir/src/terrain_recipe.rs)

| Artist control | What it changes |
| --- | --- |
| **Output** | Single stone, fracture kit, gravel or talus patch, cliff or mountain, cave or tunnel, raw crystal or cut gem. A waterfall lip and riverbed are placement contexts with water outputs. |
| **Formation** | Lithology or mineral, dimensions, bedding strike and dip, layer spacing, joint families and density, column axis and width, fold or fault controls, crystal habit or facet cut. Only show controls the selected formation uses. |
| **Weathering** | Ordered process layers. Each has intensity, feature scale, and a region mask. Give wind an azimuth and elevation, water a local flow field, and freeze–thaw a moisture and exposure mask. Show the removal, deposition, and wetness fields in preview. |
| **Placement** | Anchor and fragment count, size distribution, embed range, scatter mask, slope limit, shared bedding orientation, and clearance locks. Provide a brush, spline, and bounded region, with an exclusion mask. |
| **Material** | MatSynth recipe, stratified layers, grain and relief scale, wet sheen, patina, mineral veins, polishing, and optical settings when relevant. The finish can change without triggering a geometry cook. |
| **Variation** | Show a seed grid. Lock the silhouette, bedding, material, or individual instances and reroll only the selected stage. Derive stable sub-seeds from the recipe seed and stable IDs so edits preserve unrelated variants. |

The inspector should have a clay preview, final material preview, and one mask overlay at a time. Dragging a lever schedules a cancellable coarse cook. Releasing it schedules a refined cook. Applying a preview makes one undoable commit, with a revision check to discard stale results. Use a Polyamour node and shared inspector controls before introducing another workspace. Expose the same recipe validation and cook diagnostics to the harness.

## Formation and erosion

Make the large silhouette from asymmetric masses, clipped planes, persistent ridges, or grouped columns. Give the middle scale a coherent bedding or fracture field so visible patterns cross adjacent pieces. Use MatSynth normals and bounded relief for fine pitting, grain, and hairline cracks. Promote detail into geometry when it changes the outline, foot placement, cave clearance, or a water obstacle. SideFX’s strata and erosion examples are reference workflows for layer resistance and runoff, and NPS documentation grounds the cooling-joint and dissolution presets. [SideFX strata](https://www.sidefx.com/docs/houdini/heightfields_cop/strata.html) · [SideFX erosion](https://www.sidefx.com/docs/houdini/heightfields/erosion.html) · [NPS columnar jointing](https://www.nps.gov/subjects/volcanoes/columnar-jointing.htm) · [USGS karst aquifers](https://www.usgs.gov/mission-areas/water-resources/science/karst-aquifers?page=0)

| Family | Formation rules | Weathering cues |
| --- | --- | --- |
| **Sandstone and shale** | Alternating bed thickness and resistance, common strike/dip, cross joints, interrupted ledges. Shale splits into thinner bedding-parallel plates. | Runoff incises weaker beds. Resistant layers form ledges and release smaller plates or sand. |
| **Granite and basalt** | Granite uses intersecting joint families and unequal blocks. Columnar basalt uses a shared cooling axis and irregular polygonal spacing with transverse breaks. | Granite can keep angular blocks or round preferentially from exposed corners and joints. Basalt columns break into talus and retain long joint faces. |
| **Slate and gneiss** | Slate uses planar cleavage, distinct from bedding. Gneiss uses folded compositional bands and larger irregular fracture planes. | Slate sheds thin splinters. Differential wear can expose bands and fold hinges in gneiss. |
| **Limestone and karst** | Build beds and connected joint sets. Enlarge selected paths into chambers, slots, and conduits. | Dissolution follows wet joints and drainage. Add solution pits and attach dripstone only in eligible ceiling or floor zones. |
| **Crushed gravel and river cobble** | Gravel uses small fracture-derived chips with a size distribution. Cobble starts with a source lithology and rounds exposed corners while retaining an uneven outline. | Dry gravel collects around the shoulder and in depressions. Fluvial abrasion rounds and sorts cobble. Wetness is a separate material response. |
| **Crystals and ice** | Seed face families for raw crystal habits, explicit facet layouts for cuts, and layered or fractured volumes for ice. | Chips follow plausible cleavage or breakage patterns. Polish, frost, bubbles, and inclusions have their own masks. |

Implement the first weathering passes as bounded, deterministic field operations. Abrasion rounds exposed corners and can follow water velocity or a windward exposure field. Freeze–thaw widens moist joints and deposits angular debris downslope. Hydraulic erosion cuts where runoff concentrates and lets bed resistance protect ledges. Carbonate dissolution widens connected wet fractures. Salt weathering can add surface pits in evaporative exposure. Oxidation and lichen primarily change appearance. Wind direction must change the wear pattern for the same seed. Roundness and weathering strength should have independent controls. Start with cheap approximations, then use the existing terrain or water solves where larger-scale transport affects the result. [NPS mechanical and chemical weathering](https://www.nps.gov/common/uploads/teachers/lessonplans/Mechanical%20and%20Chemical%20Weathering.pdf)

## Assemble scenes at the right scale

- **Boulders and roadside gravel.** Start with an anchor and a default of three to five supporting fragments. Seed fracture families from the anchor, honor road and gameplay clearance from the owning scene, and vary size, burial, and orientation within the local geology. A 20–40% embed range along the terrain normal is a starting preset for loose boulders. Cap burial with support and clearance checks. Feather contact using the existing debris skirts and a narrow shared ground-material mask. Use instanced stones up close and a graded material beyond the distance where individual silhouettes read.
- **Cliffs and mountains.** Cook large ridges, valleys, faults, and drainage with the terrain pipeline. Layer outcrops and cliff slabs from the same world-space geology field. Cluster reusable variants into slope breaks and use talus to connect their bases to terrain. Introduce local volumetric chunks where walls overhang, wrap, or intersect a cave. Keep terrain, cliff, and chunk borders in the same coordinate space with shared boundary samples and transition ownership.
- **Caves and tunnels.** Use Cavewright's protected route and camera volumes as hard inputs. Subtract authored swept profiles for tunnels, or use joint-guided chambers and connectors for karst, from the host rock field. Preserve exposed bedding through mouths and cuts. Add relief and dressing outside the playable envelope. Cook render and collision from the same committed field. Test portal alignment, seam crossings, and controller traversal after a regional reseed. [Cavewright design](procedural-cave-tool-plan.md)

Use the attached asset-sheet image to define a neutral silhouette contact sheet from original procedural outputs. Cover plate stacks, upright shards, angular blocks, rounded cobbles, talus clusters, and arch silhouettes. Use Valley of the Ancient to study reusable cliff assemblies, foreground-to-background scale, and how overlaps break long edges. Epic documents packed assemblies built from Megascans. Treat triplanar projection, contact blending, and scree skirts as RockForge design choices and compare their impact with an A/B shot. [Epic's Valley of the Ancient sample guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/valley-of-the-ancient-sample-game-for-unreal-engine)

## MatSynth, gems, and ice

Bind stable material IDs and named masks for mineral mix, strata, deposition, fracture age, crevice, and moisture. A formation uses metre-scaled triplanar mapping in the shared geology frame. A loose stone uses local projection or baked UVs so the pattern follows the object. Use the terrain contact mask for soil tint and debris, oriented exposure for dust and moss, and water state for wetted roughness and film response. Export portable PBR maps and a UV layout alongside the source recipe where applicable.

Give transmissive assets dielectric reflection and volume transmission, with thickness in metres, index of refraction, absorption, roughness, and optional dispersion and scattering. Use soft turbidity and a polished surface for jade, color absorption and optional zoning for ruby, prismatic forms and inclusions for emerald, controlled cut facets and internal bounces for diamond, and clear or frosted zones with bubbles and fissures for ice. Each gets a rough and polished presentation using the same controlled lighting rig. [GIA jade](https://origin.prod.gia.edu/jade/gem-overview) · [GIA ruby](https://www.gia.edu/ruby) · [GIA emerald](https://www.gia.edu/seeing-green) · [GIA diamond optics](https://www.gia.edu/gia-news-research-colored-stone-darkness-and-brightness)

Start with raster PBR and native reference renders with internal reflections for hero assets. Export glTF transmission, volume, IOR, and dispersion where supported. The documented Three.js physical-material IOR range tops out at 2.333, below diamond's approximately 2.417. Preserve the physical parameter in the recipe and explicitly verify the chosen Three.js version and renderer. Preview diamond with a calibrated approximation until a higher-quality path passes the comparison. [Three.js physical material](https://threejs.org/docs/pages/MeshPhysicalMaterial.html) · [Three.js glTF loader](https://threejs.org/docs/pages/GLTFLoader.html) · [Khronos IOR extension](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_ior/README.md)

For the requested glassy Gaussian look, test surface-aligned Gaussian relief for frost and fine facets, and fitted lobes or receiver footprints for filtered glints and caustics. Derive them from lighting and material response. Use explicit facet geometry and dielectric optics for the core image. Keep a Gaussian effect only if camera motion and grazing-light tests show it is stable and the measured cost fits the target. [Gaussian causal field design](gaussian-causal-field-overhaul.md)

## Water that responds to the rocks

Publish an obstacle description from the same committed geometry as collision. Start with a bed and crest height raster and a solid boundary mask at the reach's solve resolution. A submerged boulder raises the bed and water can flow over it. An emergent cross-section blocks flow at the wetted boundary. Send only changed tiles to the reach solver. Let Neptune or the existing reach implementation own depth and velocity. Add or adapt the obstacle input at that seam after measuring the current path. Keep narrow falls and three-dimensional impact zones eligible for a localized FluidFlux tier.

The first shot is a fixed-camera stream with one movable boulder and two flow rates. Show split currents, a downstream wake and recovery, foam generated at shear and advected with the solved flow, and wetness on the rock. The waterfall extension uses authored crest geometry, a falling sheet, impact aeration, spray, and a wet rock skirt. Use The Witcher 3 as the visual target for readability around obstructions. Include a debug velocity view so the artist can see the effect of moving a boulder before judging foam or sparkle.

Verify blocked-face flux, through-flow within the mass-balance tolerance, lateral deflection paths, and expected changes as the rock goes from emergent to submerged. Verify moving, deleting, and undoing it removes or restores the obstacle and stale foam source. Compare the cheap water variant and the local simulation with the same camera, flow, and obstacle.

## Make iteration cheap

1. **Profile each cook stage.** Capture field evaluations, fracture candidates, extraction, attributes, mesh reduction, UV or material bake, collision bake, and GPU upload separately. The current fracture path re-enters the object cook per cell. Evaluate hoisting immutable seed and field data and bounding each cell before testing spatial pruning or parallelism.
2. **Use the cheapest representation per scale.** Use simple clipping where planar shapes fit, the current radial path for qualified objects, and sparse chunked extraction for complex topology. Use error-bounded LOD with crease, portal, and material-boundary protection. Reuse Polyamour's reducer and bake data where it meets the mesh and mask checks. Keep independent render, collision, and hydrology budgets derived from one geometry revision.
3. **Cache by stage and reuse variants.** Key stage products by canonical inputs, algorithm version, stage seed, quality tier, and any world sample revision that actually affects the output. Instance common stones by mesh and material family. Keep gravel out of the per-stone collider and water-obstacle paths unless it affects gameplay at the chosen resolution. Stream tiles, update only dirty regions, and coalesce viewport uploads.
4. **Set budgets before tuning.** Proposed starting gates on a named development Mac in release mode are p95 ≤50 ms for a coarse single-stone drag update of up to 3,072 triangles and p95 ≤250 ms for geometry-only release refinement up to 12,288 triangles. Report field cook and upload separately with 100 seeded edits and cold/warm results. For the stream fixture, start with an incremental target of ≤2 ms GPU at 1080p on a named 60 Hz target. Record driver, graphics tier, peak resident memory, visible instances, and changed chunk counts. Establish separate export-bake budgets after the baseline run.

## Delivery sequence and release gates

| Milestone | Working deliverable | Exit check |
| --- | --- | --- |
| **1. Rock workbench** | Versioned recipe, existing five presets, basic directional wear and rounding, seed gallery, clay and mask views, grounded cluster, baked Three.js review. | Old recipes load. Editor, SOP, and headless cooker agree on the resolved recipe and geometry signature. Fixed seeds survive save/reopen and undo/redo. Closed stones have consistent winding and no invalid triangles. Fractured sets preserve piece IDs and relative transforms. A clay contact sheet reads as five different forms under rotating light. |
| **2. Landscape and roadside** | Shared geology frame, cliff and ridge integration, talus, shoulder brush/spline, MatSynth strata/contact, budgeted instancing and LOD. | Neutral panoramas show continuous beds across module boundaries and no floating contact. Rebuild one tile without changing adjacent seeds or locked anchors. Record a baseline comparison on roadside gravel and a cliff shot. |
| **3. Cave and tunnel** | Authored sweep and limestone mode, protected space, chunked extraction, portal stitching, collision and navigation handoff. | Seam test, collision-clearance test, and a controller traverse both ways along the test route after a local edit. The test catches accidental bypasses and blocked passages. |
| **4. River and waterfall** | Rock obstacle adapter, ledge spill, downstream foam, rock wetness, waterfall sheet and impact spray. Depends on the assembly and collision contract from milestone 2. | Fixed-tick replay passes the flow and obstacle checks above. Side-by-side captures demonstrate that moving the boulder changes trajectories before foam is added. |
| **5. Mineral and ice library** | Raw and cut geometry, jade, ruby, emerald, diamond and ice presets, MatSynth finishes, native optics comparison and portable export. Starts after the recipe and mask contract in milestone 1. | Close-up turntables compared against native reference renders under overcast, grazing, and moving point light. Report platform fallback differences and inspect for highlight shimmer and broken refraction. |

Keep four release fixtures under the same review harness. Use a seed and material gallery, a mountain road with a cliff and shoulder gravel, a limestone cave with an authored tunnel portal, and a river reach with a waterfall. Each fixture records recipe, seed, camera, lighting, geometry and collision counts, cook timing, and relevant invariants. Define deterministic serialization and stable IDs across supported platforms. Compare floating-point meshes and rendered output with explicit tolerances where cross-platform bit equality is impractical.

The first implementation ticket is **one editable layered-sandstone boulder** that runs through the existing SOP and viewport. Move diameter, height, bedding dip, wind direction, weathering intensity, and seed independently. Verify the source recipe survives a round trip, then cook the same seed into a terrain-grounded cluster and export its baked preview to Three.js. This exercises every seam the five-preset workbench needs before expanding the geology library.

## Run RockForge

- In Worldcraft, choose **Add → Add rock**, then open **Quick → RockForge**. Studio Obsidian has **Add rock** in the 3D viewport. The inspector's draft can change the formation, finish, structural controls, and ordered weathering layers. The clay, material, and mask views show the same geometry. Use **Apply** to commit the draft and undo or redo the operation with the regular scene history.
- Choose a **Silhouette** preset for a layered stack, upright shard, joint block, river-worn flat cobble, modular cliff, or layered arch. Set the formation and bedding before tuning wear. Slate and sandstone start with different fracture families and layer spacing. A site's major joint and bedding directions should remain visible when materials are switched off. [NPS columnar jointing](https://www.nps.gov/subjects/volcanoes/columnar-jointing.htm) · [USGS bedding and landforms](https://irma.nps.gov/DataStore/FileSource/Get/545453?filename=King_1948_GeologyoftheSouthernGuadalupeMountainsTexas.pdf#page=75)
- For a cave or tunnel, open **Terrain cave placement**, choose the accepted terrain tile, and enter the world-space route within that tile. **Preview terrain cave** shows the replacement surface and **Apply terrain cave** commits it. Terrain and player collision use that replacement mesh. **Detach cave** restores the terrain without the cut. Protected road decks and pads can reject an opening while allowing a passage beneath them.
- In Polyamour, add a **RockForge** recipe operator. It emits geological point masks and primitive piece IDs with the geometry. Existing graphs with the earlier RockForge operator continue to load.
- Headless callers can use `foreplay/rockforge_preview` and `foreplay/rockforge_commit`. Pass the preview's `scene_revision` as `expected_scene_revision` when committing against that preview. For a mountain ridge or cliff on a supplied terrain tile, use `foreplay/terrain_preview` or `foreplay/terrain_commit` with `rockforge: { feature_id, points_m, recipe }`. The accepted terrain and the formation recipe are saved together.
- To generate portable GLBs and native multi-angle PNG references, run the gallery command below. Remove `--references` for assets and the timing manifest only. GLBs embed MatSynth base color, occlusion and roughness, and tangent-space normal atlases. Asset extras retain the recipe.

```sh
cargo run -p foreplay-export --example rockforge_gallery -- /tmp/foreplay-rockforge-gallery --references
cargo run -p foreplay-export --example rockforge_gallery -- /tmp/foreplay-geology-study --study
```

Generate the interactive Three.js review project and run its local preview.

```sh
cargo run -p foreplay-threejs --example rockforge_preview -- /tmp/foreplay-rockforge-web
npm --prefix /tmp/foreplay-rockforge-web install
npm --prefix /tmp/foreplay-rockforge-web run dev
```

Verify the terrain-bound portals and boulder obstacle adapter in the player.

```sh
cargo test --locked -p foreplay-player --test rockforge_world
cargo test --locked -p foreplay-player --lib rock_water
```

The geometry benchmark runs 100 timed cooks per tier after five warm-up cooks. On an Apple M5 Mac with 16 GiB of memory, the final typed presets measured **16.26 ms p95** at 3,072 triangles and **44.57 ms p95** at 12,288 triangles during the integration build. These measurements cover CPU geometry cooking.

```sh
cargo run --release -p foreplay-core --example rockforge_bench
```

The [geology study](rockforge-geology-study.png) renders the same cooked geometry as clay and in its mineral finish, with a second seed for each form. The native reference evaluates mineral colour, erosion, roughness, and relief at the ray hit. GLB materials bake these fields into textures. The live player evaluates MatSynth colour, roughness, relief and weathering coatings per pixel in its unified raster pass. Procedural relief fades under the pixel footprint, so the material needs no texture atlas or extra triangles. The software renderer uses vertex colour. Dense loose rocks select a visual meshlet cut against projected screen error while keeping the original collision geometry. [Epic virtualized geometry reference](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine)


## Live weathering gallery

Run this on a machine with Foreplay's hardware renderer, then open the loopback URL printed by the example.

```sh
cargo run --locked -p foreplay-player --example rockforge_lab
```

RockForge Field Lab covers 45 authored rock forms and 11 crystal, gem, and ice specimens. Each card cooks a seeded production recipe. Compare pairs use the same camera, lighting, seed, and original bounds. Select a weathering process and adjust intensity, feature size, direction, elevation, or height limits. The lower intensity range is suited to detail edits. Near 100%, exposed faces, softer beds, and crevices show deeper wear while the generator keeps a solid core. Drag either frame to orbit both or scroll to zoom. The surface shading selector compares the live MatSynth pass with the equivalent vertex-colour fallback. The reference shapes include a broken talus outcrop, staggered joint wall, raked slabs, shard cluster, and narrow rock window. The live crystal examples show their faceted shape and finish. Refractive interiors and dispersion remain in the offline and glTF material paths.

Use **MatSynth attribute splats** in the editor to author up to four local Gaussian fields. Each field sets the target, centre, three axis spreads, and strength. Moisture, iron oxide, lichen, and salt blend into the same masks derived by the weathering passes. The Field Lab previews one field at a time with placement and spread controls. Splat edits preserve topology and collision. The native shader and offline material sampler share the same falloff and blending rule.
