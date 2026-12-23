# Procedural Flora in Foreplay

The first deliverable is an original Rainline hornbeam that an artist can edit
in WorldForge and inspect from a single leaf to a stand. The scene should save a
versioned recipe, a seed and its placement. The editor, player and asset cooker
should resolve that recipe through the same growth and material code. Keep
Rainline's current foliage available as a calibration scene during the work.

## What the reference study supports

The [Electric Dreams archive](biome.md) records asset families and placement
metadata. Its original leaf mesh payloads are absent from the documented local
install paths. The catalogue includes European hornbeam, ivy, beech fern,
elderberry, clover, moss and litter. Counts in the archive describe packages.
Epic's documentation describes assemblies and a four-point support test used
to place clover on rocky ground. [Electric Dreams PCG](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-content-generation-in-electric-dreams#flat-area-detector)

Rainline's [CC0 controls](../../../crates/foreplay-player/src/bin/rainline/data/PROVENANCE.md)
provide direct measurements. Across two Poly Haven Island Tree assets, 3,354
separate blade meshes use 24 triangles each. The median blade chord is about
11 cm and the median width-to-chord ratio is 0.38. The tevy beech uses
multi-leaf sprays with a median card span of 1.50 m, useful for measuring
silhouette and coverage at distance. The five embedded tree GLBs account for
24.16 MiB.

Use individual botanical dimensions to bound the generated blade. Start the
hornbeam preset at 5–13 cm with alternate attachment, a double-toothed margin
and typically 10–18 vein pairs. Start the beech at 4–9 cm with an oval contour,
pointed tip and 5–9 vein pairs. Keep species scale independent of the card or
branch size. [Oregon State hornbeam](https://landscapeplants.oregonstate.edu/plants/carpinus-betulus) · [Kew beech](https://growwild.kew.org/plants/common-beech)

## Dryad tools to bring into the workflow

Dryad's 21 presets are editable gene vectors with structural seeds. Beech,
birch, elm, maple and fern are useful starting points for Rainline's plant
families. It exposes blade width, length, tip, serration and lobing alongside
tree and crown controls, with seed-only rerolls and a separate leaf-card
preview. Its procedural leaf texture uses a Gielis contour and a vein
generator. These are useful interface and algorithm references for an Arbor
preset that adds measured blade geometry. [Dryad presets](https://github.com/owenyuwono/dryad/blob/e85729b779708c50b7d65ddd34d524f42da88705/src/presets.js) · [Dryad controls](https://github.com/owenyuwono/dryad/blob/e85729b779708c50b7d65ddd34d524f42da88705/src/main.js) · [Dryad architecture](https://github.com/owenyuwono/dryad/blob/e85729b779708c50b7d65ddd34d524f42da88705/CLAUDE.md)

Foreplay's [WorldForge panel](../../../crates/foreplay-editor/src/tabs/world_forge_dock.rs)
already has five tree and four climate presets, seed, maturity, shyness, scale,
placement and stand generation. The [viewport's Arbor resolver](../../../crates/foreplay-editor/src/tabs/viewport_3d.rs)
reconstructs a genome from a broad species category and uses default climate
and fixed maturity. The canopy radius currently contributes to a derived hash.
The first GUI change is to persist the full resolved inputs through
`EditorCommand` and use them in the viewport and player. Keep legacy scenes
readable by resolving their existing metadata once through the same path.

## Implementation order

1. **Author one specimen end to end.** Add a typed tree recipe to Foreplay IR
   with stable preset IDs, a seed and user overrides. Build a preset browser
   with save-as and same-recipe seed variants. Expose height and crown ranges in
   metres, branch angles in degrees, branch order, canopy start, density, and
   shyness. Show a per-leaf, shoot, tree and stand preview. Coalesce slider
   drags into undoable edits and highlight the parameters that changed.
2. **Generate the hornbeam blade and shoot in Flora.** Extend
   [species recipes](../../../crates/foreplay-flora/src/species.rs) with a
   continuous outline profile, camber, cup, twist, edge detail, petiole and
   vein spacing. Use the existing coverage shapes as the starting contour and
   place real curved blades along short shoots anchored to the branch
   hierarchy. Retain the existing packed leaf instance ABI. Let artists adjust
   colour, vein contrast, front and back roughness, translucency and moisture
   through a generated material. Use the same alpha and wind pose in the
   colour, depth and shadow passes.
3. **Keep the tree coherent across distances.** Generate twig sprays and
   distance representations from the same specimen. Group repeated shoots
   into shared geometry, stream compact instances, and select representation by
   projected size. Reuse [Flora's GPU renderer](../../../crates/foreplay-flora/src/render.rs)
   and relightable clusters so Rainline can stop flattening every tree into one
   CPU mesh. Let artists inspect coverage, shadow transmission, winding and
   active LOD with real renderer counters. Replace the distant beech first as a
   performance check, then apply the hornbeam to one creek-side hero anchor.
4. **Grow a forest floor.** Generate pinnate ferns from curved frond axes,
   saplings from juvenile broadleaf recipes, and separate low herb, sedge and
   climbing forms. Use canopy light, moisture, slope and substrate to control
   their ranges and clusters. Grow vines along actual support surfaces, plant
   ferns on usable ledges, and build moss and litter with MatSynth. Keep
   clearances for the authored route and watercourse. Tag any animal work as a
   separate authoring problem.

## What would make the tool stronger

Use Dryad's quick specimen editing and Unreal's PVE growth graphs, grafts and
Nanite foliage assemblies as benchmarks. Foreplay's target is a short path from
an editable blade to a streamed forest, with pinned local edits, matching
preview and runtime, and measurable costs for each change. [Unreal PVE](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-vegetation-editor-in-unreal-engine) · [Unreal Nanite Foliage](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage)

- Time the same authoring task on each tool. Start from a preset, narrow and
  cup a hornbeam leaf, open a gap in a crown, and place the new tree in a
  forty-tree stand. Record time to preview and time to a playable build.
- Freeze placement IDs, terrain, sun, exposure and wind. Compare macro blades
  and shoots, 2 m, 10 m, 30 m and 80 m tree views, and the same walking path.
  Inspect leaf attachment, silhouette, backlighting, canopy gaps and shadow
  density through LOD transitions.
- Initial numeric gates are deterministic re-cooks on the same target, petiole
  attachment within 5 mm of its owning twig, at most five percentage points
  of projected crown coverage change at a LOD transition, and zero embedded
  reference tree GLB bytes in the procedural shipping build. Record warmed p95
  foliage GPU time, resident memory and packaged bytes. Compare measured
  results on the same hardware before claiming a quality or speed advantage.
