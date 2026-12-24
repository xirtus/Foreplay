# Surface, lighting and physics evidence

The surface pass adds technical settings, typed material links and Niagara wires to the existing project indices. It uses the Unreal package reader on local editor packages. Native executable evidence is handled by the separate REA pass. No game or shader needs to run to verify these records.

## Six-project capture

Each project carries two receipts. `surface-index.json` summarizes locally verified archive records. `surface-recipes.json` groups graph paths, signal families, explicit settings and collision shape combinations from the same private rows.

| Project | Eligible packages | Art exports examined | Material links | Named routes matched / unresolved | Niagara pin tables | Reciprocal wires |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [City](../city-sample/surface-index.json) | 126,754 | 25,720 | 24,108 | 1,120 / 2 | 6,642 | 9,334 |
| [Electric Dreams](../electric-dreams-env/surface-index.json) | 6,009 | 8,027 | 5,611 | 183 / 0 | 1,458 | 2,283 |
| [Fluid Flux](../fluid-flux/surface-index.json) | 653 | 948 | 13,257 | 173 / 1 | 6,883 | 11,009 |
| [Hyper](surface-index.json) | 3,132 | 3,310 | 12,281 | 121 / 2 | 7,726 | 9,071 |
| [Lyra](../lyra-starter-game/surface-index.json) | 2,315 | 894 | 8,528 | 173 / 0 | 8,601 | 10,943 |
| [Voyager](../voyager-fps/surface-index.json) | 3,185 | 2,090 | 16,766 | 177 / 0 | 4,769 | 5,299 |
| **Total** | **142,048** | **40,989** | **80,551** | **1,947 / 5** | **36,079** | **47,939** |

Selection begins with 143,347 packages containing recognized technical export types. A conservative path and object-name filter excludes combat-specific material. All totals refer to the remaining selection. Art exports include embedded textures and other subobjects, so a package can contribute many. Of 40,989 parsed art exports, 38,042 had at least one recognized setting. Across all 1,505,523 selected objects the scan collected 3,881,948 explicit values including counts, enumerations and flags. Repeated instances are counted individually. Missing properties can be inherited, omitted defaults or unsupported types.

## Applying the observations in original Rust content

- **Surface composition.** [Fluid Flux](../fluid-flux/surface-recipes.json) has 539 distinct local function-call package pairs and one caller reaches 99 other function packages. Split reusable operations by input type and update rate. For a water pass, share one continuous displacement field across the surface normal, shoreline mask and wetness sampler. Cache derived inputs once per simulation tick. Thirty-five displacement inputs in this capture have an upstream function call and 26 have an upstream UV operation. The two counts can overlap.
- **Vegetation and detail.** [Electric Dreams](../electric-dreams-env/surface-recipes.json) has five explicit foliage cull intervals from 500 to 1,200 native units. Treat this small sample as a prompt to test separate fade and disappearance distances per species. Reserve paths and architecture before placing the understory. Keep screen-size thresholds, per-platform overrides and density scaling separate. A serialized zero can mean an automatic LOD choice.
- **Lighting.** [Lyra](../lyra-starter-game/surface-recipes.json) has 100 explicit point-light attenuation settings with median 300 and 40 rectangular-light settings with median 500 in native units. Test spatially bounded light lists for shop windows and small lantern clusters. Measure exposure and shadow cost independently. The figures do not imply a calibrated photometric target.
- **VFX.** [Hyper](surface-recipes.json) includes 1,593 function-call to parameter-write wires and 1,404 write-to-call wires. In a Rust particle pipeline, model parameter reads and writes explicitly before choosing CPU or GPU simulation. Validate that every consumer has an initialized source and keep emitter bounds separate from rendering detail.
- **Collision.** [City](../city-sample/surface-recipes.json) has 1,314 bodies with box-only shape arrays and 2,839 with convex-only arrays. [Voyager](../voyager-fps/surface-recipes.json) has 413 with capsule-only arrays. Use simple envelopes for buildings, capsule sweeps for characters and compound shapes for irregular props. The counts show authored shape families, without their vertices, primitive transforms or dimensions. No explicit shapes does not imply collision is disabled.
- **Live example.** The original Lantern Reach façades in `showcase_village.rs` and actor clearance in `showcase/village.rs` share the same shop plan. Walls, awnings, glass, copper and timber are separate material classes. Collision uses wall and doorstep extents, allowing the detailed visible geometry to change independently.

## Readers and checks

The per-project property vault supplies ordinary tagged settings. Three City packages use the checksum-verified UE4 supplement. The reader reopens bounded export ranges to recover technical settings for omitted art classes, material inputs, platform overrides and Niagara pins. SQLite metadata is checked against the archive receipt, compressed table objects against their own digests and the decoded property stream against its SHA-256. The surface pass independently hashed 135,762 source packages up to 2 MiB. For larger files it checks file size and records a SHA-256 over offsets, lengths and bytes of the read ranges. This latter check cannot detect a change confined to an unread bulk payload. The complete earlier file hashes remain in the reference index.

The ignored private surface file stores numeric package and export IDs, engine classes, selected technical settings, port selectors and graph edges. No models, geometry, source code, shader bodies, media, transforms, node positions or artist labels are saved by this pass. Array sockets preserve serialized order. Their static property index is distinct from their ordinal in the containing array.

- [Reader](../../../scripts/ue_surface_nodes.py) follows the editor layout of `FExpressionInput::Serialize` and typed material inputs in `Engine/Private/Materials/MaterialShared.cpp` and `Engine/Public/MaterialExpressionIO.h`. It checks object ranges, expression classes, FName indices, output selectors, channel masks and record boundaries. Disconnected sockets can use output −1. Material connections are single serialized references. Named reroutes additionally require a declaration reference and matching GUID. Five usages had no matching declaration and stay disconnected.
- Per-platform and quality values follow `TPerPlatformProperty` in `CoreUObject/Public/UObject/PerPlatformPropertiesImpl.inl` and `FPerQualityLevelProperty::StreamArchive` in `Engine/Private/PerQualityLevelProperties.cpp`. Texture source dimensions describe serialized metadata, including previews and generated subobjects. They are unsuitable for estimating resident GPU bytes.
- [Index](../../../scripts/ue_surface_index.py) uses the shared graph reader for Niagara. Each wire must have opposite directions and reciprocal owner/GUID references. The six projects supplied 153,023 pins and 95,878 link references, with zero unpaired references.
- [Recipes](../../../scripts/ue_surface_recipes.py) walks actual upstream connections with cycle guards. Sample ancestors must feed a texture operation. A time signal reaching a different input of the same blend does not qualify. The pass counts graph structure, including possible static-switch alternatives. It does not execute shaders or flatten function bodies across call sites. Numeric percentiles use nearest rank on explicit values.

Run offline from the workspace root with Python 3.14 or newer and the private vaults.

```sh
python3 -B scripts/ue_surface_tests.py
for key in city-sample electric-dreams-env fluid-flux hyper-gamedev-suite lyra-starter-game voyager-fps
do
    python3 -B scripts/ue_surface_index.py "$key" --verify
    python3 -B scripts/ue_surface_recipes.py "$key"
done
```

To regenerate a single project, supply its matching assembled root. These commands replace only its derived surface records and receipts.

```sh
python3 -B scripts/ue_surface_index.py "$key" --root "$PROJECT"
python3 -B scripts/ue_surface_recipes.py --write "$key"
```

### Additional Moore pass

The later `moores-rpg` archive is separate from the original six-project totals. Its [surface index](../moores-rpg/surface-index.json) covers 4,626 packages, 157,245 settings, 12,588 material links, 11,478 Niagara pin tables and 12,603 reciprocal wires with zero unpaired pin references. Two named reroutes remain unresolved. The same commands regenerate and verify this project.
