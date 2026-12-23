# Foreplay and Polyamour environment megawave

Build one environment workflow from first landform to playable world. An artist should be able to shape a hillside, move a road or stream, adjust the contact between rock and soil, paint a clearing, scrub a storm and inspect the result from a player camera. Each edit should recook only the affected area and keep existing placements, grades and outlets where they are still valid.

The starting points are [TerrainForge’s measured terrain study](../../design/terrainforge.md), [the 23 Blender references](environment-reference-catalog.md), and [the moonshot experiments](environment-wild-bets.md). This is a Track X/F plan. New or opted-in scenes use the upgraded paths after the gates pass. Track H keeps its source-faithful playback and evidence.

Fernbank’s [live brush review](../../design/fernbank-terrainforge-review.html) records the first integrated slice. It includes an editor-to-player revision queue, before and after terrain captures, runoff ledger, local vegetation uploads, and exact road and river support checks. Its measurements cover the coastal fixture and current Metal capture build.

## One editable scene, one accepted surface

Authoring data belongs in versioned `foreplay-ir` recipes and existing scene commands. Worldcraft, Polyamour, Rust, the graph and MCP all submit the same edit. The scene persists authored strokes, splines, protected surfaces, seeds, overrides and asset references. Derived meshes, texture masks, scatter and simulator caches carry the accepted revision they came from.

```mermaid
flowchart LR
    A[Worldcraft and Polyamour] --> I[Foreplay IR and EditorCommand]
    B[MCP, visual graph, scripts] --> I
    I --> T[TerrainForge metric surface]
    T --> R[Causeway grades and RockForge geometry]
    R --> S[Accepted terrain and support revision]
    S --> H[Neptune drainage and contact]
    S --> V[Arbor and PCG placement]
    H --> M[Polyamour materials and weather masks]
    V --> M
    M --> P[Player, native renderer and export]
    S --> P
```

- **Stable handoff.** A tile carries metric extents and spacing, source identity, revision, height and support references and named layers. Include horizontal and vertical datums whenever a recipe represents a surveyed site. Start with height, normal/slope, exposure, erodibility, flow and protected surface masks. Add material, loose soil, hydrology and ecological fields through their owning systems when an actual consumer needs them.
- **One owner per physical quantity.** TerrainForge owns terrain edits. Causeway owns the built road profile, crossfall and wheel support. RockForge supplies explicit cliff and cave geometry. Neptune owns dynamic water state. `foreplay-sim` owns gameplay-relevant weather and ecology at the time scale each needs. Wetness, water optics, vegetation motion and surface shading consume those states. A physical change from water, weather or gameplay is a new bounded terrain or simulator edit with a defined update order.
- **Publish coherent revisions.** A preview can update in place with approximate shading. The player installs a completed revision with matched terrain, essential collision, road support and outlets. Replaced tile jobs can be canceled. A failed cook leaves the last accepted revision available. Derived payloads use stable IDs and revision keys, so a brush edit leaves neighboring trees, rocks and gameplay state intact.
- **Share authoring, specialize outputs.** Polyamour’s SOP graph and Live-Link own editable mesh workflows. Dense metric fields stay in `foreplay-terrain`; topology and explicit assets stay in Polyamour and RockForge. Derive baked PBR textures, clipmap pages, meshlets, impostors and browser exports from the same accepted inputs. The editor can mark the preview quality and show what changed before committing.

## Delivery waves

| Wave | Build on | Work and exit gate |
| --- | --- | --- |
| **0. Evidence and fixtures** `[semantic]` | Terrain benchmark, mounted UE measurements, Causeway and RockForge witnesses, Rainline and Fernbank replays | Freeze camera paths, settings and baseline scene revisions. Capture a forested hillside with exposed rock, arid ground with wind direction, and a town road feeding an estuary. Set tolerances before implementation. Every fixture produces restoration, contact, drainage and resource receipts. Use public docs and locally authorized samples. |
| **1. TerrainForge, RockForge and Causeway** `[semantic]` | `terrain_recipe`, TerrainGraph, hydraulic/thermal/aeolian solvers, `local_edit`, cliff and cave binding, Causeway corridors | Promote the new ground profiles into the editor with footprint and grade controls. Make imported DEMs respect scale, source resolution and data gaps. Add a mask inspector for incision, deposition, bedding and exposure. Fit bedrock faces and roads to the accepted topography and author paired banks, ditches and cut/fill. Exit on proven drainage terminals, unchanged protected samples, seam agreement, and wheel and foot support on final triangles. |
| **2. Polyamour environment authoring** `[semantic]` | `sop_dag`, `rock_authoring`, `live_bakers`, `scene_cow`, `live_link`, `poly_cop`, existing Worldcraft terrain and road tabs | Make heightfield brushes, curves, explicit terrain/support previews and wet/dry material inspection available in the same authoring session. Add nondestructive contact blending with painted force/block masks, bounded provisional edits, and A/B revision comparison. Gate a local brush and curve edit through preview, undo/redo, save/reload, headless replay and player install. |
| **3. Biomes, scatter and wildlife** `[semantic]` | Arbor, `arbor_geometry`, `pcg_biome_assemblies`, `pcg_graph`, `arbor_physics`, `flock`, `living_world` | Ship editable native biome presets with species, stage, density and canopy structure. Transfer terrain slope, moisture and exclusion masks into scatter. Add sparse rigid-body placement for difficult contacts. Build hero trees and vine splines in Polyamour, derive cards and impostors from the same asset, and tie wildlife paths to habitat and traversability. Gate a forest edge, rocky slope and town clearing on placement, IDs, wind and LOD transitions, collisions and replay. |
| **4. Water, weather and sky** `[semantic]` | Neptune/FluidFlux, `surface_water`, `fluid_ecs`, `fluid_flip_gpu`, river spline emitters, `weather_surface`, `water`, `celestial`, `ifft_ocean` | A river edit moves the bed, water, shoreline masks and placements together. Connect catchments, deck outlets and coastal water. Add low-cost look development with matching final simulation handoff, bounded FLIP effects, wakes and optics. Drive sunlight, cloud shadow, wind and seasonal drying from shared environment state. Gate one fixed rain event and a boat/shore transition with a closed water ledger, correct inlet/outlet, grip and wetness agreement, and stable rendering across water levels of detail. |
| **5. Runtime quality, export and migration** `[mechanical]` and `[semantic]` | Sparse clipmap, GPU instance culling, `qem_impostor_baker`, meshlets, WGPU and Three.js compiler | Profile each representation with identical inputs. Package recipe provenance, adaptive LOD and required geometry/material layers for native and web. Migrate one owner and consumer at a time, then remove overlapping native preview or runtime paths after they pass the fixtures. Gate render and physics agreement, quality across distances, cook and frame budgets, RAM/VRAM, streamed bytes and baseline-scene reload. |

Wave 0 establishes baselines for all work. Wave 1 starts with terrain and its road/rock consumers. Wave 2 can prototype the editor preview against the Wave 0 fixture while the Wave 1 contract settles. Waves 3 and 4 can then proceed independently against the accepted surface contract. Wave 5 measures and packages each accepted wave as it lands.

## The first end-to-end delivery

Use the existing Fernbank paved coastal reach and its approved terrain recipe. Add a Polyamour brush that previews a bounded hillside edit, one view of cut/fill and drainage, and one Flora/Arbor placement layer driven by the accepted terrain. Move a road approach or a hillside stroke, commit, reopen the scene and run a rain replay plus the native drive camera. A failed drainage or road check blocks that revision. This slice proves the editor, cook, native player and simulator are using the same data before expanding to an arid fixture or city.

Proof for each playable fixture includes a fixed ground-level and wide camera, a before/after render pair, slope and relief statistics by surface class, named outfalls, height/normal error at tile seams, rendered triangle vs. support tests, and a short clip of a driven or walked route. Add dry, wet and dusk captures as the relevant features land. Keep repeatable terrain benchmarks runnable without third-party samples.

## Performance and promotion

Measure preview latency after the first edit, final cook time, the work redone by a local edit, path p50/p95 CPU and GPU frame time, peak resident RAM/VRAM and streamed/uploaded bytes. Record native and web outputs independently. For an Unreal comparison, match camera path, image settings, lighting intent, visible geometry and collision quality. Only claim superiority on metrics the paired evidence supports.

Start the target sheet with p95 interactive edit feedback under 150 ms, no recook outside the edit’s dependency bounds, and playable native frame budgets of 16.7 ms on the desktop fixture and 33.3 ms on the handheld fixture. Record visual and support tolerances at the corresponding sample pitch. These are proposed targets for Wave 0 to calibrate on named hardware and the frozen baseline.

Before a wave begins, each authorized research agent investigates at least **12 distinct alternatives or moonshots**, generally with a few deliberately wild extras. Each names a prototype, baseline, measurable gain and failure condition. Run quick probes where practical and keep the full set and available evidence in the research note. Promote the strongest ideas when an isolated experiment wins on the same fixture and honors the existing terrain, support and scene contracts.
