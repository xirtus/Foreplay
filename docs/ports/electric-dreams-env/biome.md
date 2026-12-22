# Electric Dreams technical coverage for Golden

## What to keep

Golden builds and runs without Electric Dreams. To keep the local technical evidence, preserve the private `port_mounts/port-archives/electric-dreams-env/` tree alongside the tracked receipts and scripts. That tree includes a 56,504,320-byte package index, a 53,002,725-byte compressed property stream, shader and behavior metadata, and two measurement caches totaling 161,992,052 bytes. These caches are ignored by Git. Back them up separately if they will be needed elsewhere.

The original project or a verified way to restore it is still necessary to open the project, inspect omitted bulk data, regenerate the measurements, run the authored graphs or recover meshes, textures, sounds and other original assets. The project is 60,472,322,963 bytes in the placement manifest. Of that, 13,520,445,245 bytes belong to a single derived-data cache. No verification command below reads that cache. No project files were changed or removed. The live placement check compared paths and sizes for 23,461 files, then verified all 18 graph hashes. The terrain and instance passes independently checked the digests of each source package they read. This was not a fresh full-project hash pass.

## Recheck without the source project

Run these from the Foreplay root with the private archive mounted.

```sh
python3 -B scripts/ue_electric_tests.py
python3 -B scripts/ue_electric_biome.py
python3 -B scripts/ue_electric_terrain.py
python3 -B scripts/ue_electric_instances.py
```

To deliberately rebuild from the installed project, use the [offline codec build](../hyper-gamedev-suite/surface-runtime.md) and the existing matching index and property vault. The source versions of the last two commands refresh private measurements and public aggregate receipts.

```sh
root="$HOME/Documents/Unreal Projects/ElectricDreamsEnv"
codec="$CARGO_TARGET_DIR/release/foreplay-surface-codec"
python3 -B scripts/ue_electric_biome.py --source "$root"
python3 -B scripts/ue_electric_terrain.py --root "$root" --codec "$codec"
python3 -B scripts/ue_electric_instances.py --root "$root"
```

## Measured scope

- **[Rules and coverage](biome.json).** All 23,388 package paths in the property vault match the indexed classes. Across the 18 PCG graphs, 21,876 PCG exports have tagged properties. The existing reader decoded 56,716 top-level values. One 85-byte `PCGCreatePointsSettings.PointsToCreate` array required a separate native check. Its entry count, optional-field mask and 10 doubles identify one unit-scale transform with no additional attributes. This follows `FPCGPoint::Serialize` in `PCG/Private/PCGPoint.cpp`. The cache keeps just the transform alongside the terrain measurements. Nested property coverage and execution of defaults or overrides are separate questions.
- **Graph semantics.** All 2,385 wires passed endpoint ownership, direction and reciprocal membership checks. Of 21 distinct noise → density → transform paths, three directly continue into a mesh spawner. Fourteen sampler settings, 65 difference settings and 11 self-pruning settings support separating sampling, exclusion and spacing stages. The 45 weighted selectors contain 111 entries. Explicit sampler density spans 0.00025–1 point per square metre. These figures count serialized settings, including inactive nodes. Omitted defaults do not contribute to parameter medians.
- **[Elevation](elevation.json).** The private 24,372,561-byte file begins with `FPELEV01` and the point transform. Each tile record has a little-endian package ID, component export ID, compressed size, two double local bounds and zlib-compressed unsigned 16-bit height codes. Local height is `(code - 32768) / 128` before applying actor scale. Tile addressing and landscape identity come from property records. All 2,064 active 128² tiles pass local bounds checks. Of those, 1,420 vary in elevation. Three grids with 516 proxies contain 33,307,531 distinct sample positions. All 510,976 neighboring sample comparisons match. The 2,064 edit-layer weight records contain empty texture and layer-allocation lists and the components have no active painted weight maps. The height reader does not infer procedural material weights or retain color and normal channels.
- **[Placement](instances.json).** The 137,619,491-byte `FPEINST1` measurement file groups 5,190,406 editor matrix rows by package and component IDs. All 57,390 eligible streams in 3,485 packages passed stride, count, affine-column and adjacent custom-data header checks. Four are empty. The common source path filter excludes 30 components. A group contains four little-endian u32 values for package ID, export ID, row count and compressed size, then a zlib stream. Each 30-byte row holds three local translation floats followed by nine half-precision basis entries in row order. This is lossy. Use the local component hierarchy when interpreting placements. Editor assemblies, alternate maps, generated resources and templates can overlap. This count does not measure unique visible actors.

## Golden adaptation

[The core adapter](../../../crates/foreplay-core/src/biome_patch.rs) samples an irregular grid, modulates density with coherent noise, chooses weighted growth forms and prunes against reserved root radii. [The showcase layer](../../../crates/foreplay-player/src/showcase_biome.rs) samples the actual triangle surface at two radii. Symmetric neighbors estimate local concavity independently of altitude. Steep slopes and exposed ridges reduce site capacity. Dry sites favor yucca, sheltered understory supports folded fern fronds, and placement shares clearance masks with the playable routes. The field approximates moisture from local relief. It does not simulate groundwater. All foliage geometry, climate rules and coefficients are original and use the game terrain directly.

The two `showcase_biome` tests cover deterministic repeat generation, flat and sloped controls, concave and convex masks, actual root elevations, clearance, nondegenerate faces and triangle budgets on all five courses. They produced 500 fern clusters and 1,266–31,034 triangles per course in the tested configuration.
