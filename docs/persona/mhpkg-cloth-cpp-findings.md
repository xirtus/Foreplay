# MC Tina `.mhpkg` ChaosClothAsset C++ probe: render and simulation arrays

**Status: render mesh arrays dumped for all three ClothAssets; simulation
arrays dumped for two.** The ChaosClothAsset plugin was loaded through a
temporary UE 5.9 C++ module, `GetClothCollections()` and
`FCollectionClothConstFacade` were read directly, and the actual vertex,
index, UV, colour, tangents, normals, bone-influence and simulation arrays
were serialized. This is not reflected metadata: the block checks below were
made by re-reading the written binary.

This is the next payload round after
[mhpkg-groom-cpp-findings.md](mhpkg-groom-cpp-findings.md). The groom files,
Rust/Cargo files and prior-round outputs were not changed. New files only.

- Engine: `5.9.0-61469031+++UE5+Release-5.9`; commandlet `ClothCppProbe`;
  module loading phase `PostDefault`.
- Result JSON: [persona-mc-tina-cloth-cpp.json](../../port_mounts/persona-mc-tina-cloth-cpp.json)
- Text view: [persona-mc-tina-cloth-cpp.txt](../../port_mounts/persona-mc-tina-cloth-cpp.txt)
- Flat mesh data: [persona-mc-tina-cloth-cpp-data.bin](../../port_mounts/persona-mc-tina-cloth-cpp-data.bin)
  — **10,138,584 bytes**, 126 contiguous blocks.
- Loader manifest: [persona-mc-tina-cloth-cpp-manifest.json](../../port_mounts/persona-mc-tina-cloth-cpp-manifest.json)
- Raw commandlet TSV: [persona-mc-tina-cloth-cpp-raw.txt](../../port_mounts/persona-mc-tina-cloth-cpp-raw.txt)
- Run/build logs: [run](../../port_mounts/persona-mc-tina-cloth-cpp-run.txt) and
  [build](../../port_mounts/persona-mc-tina-cloth-cpp-build.txt).
- C++ source and build notes:
  [scripts/ue_persona_cloth_cpp_probe_src/README.md](../../scripts/ue_persona_cloth_cpp_probe_src/README.md)
- Validator / manifest generator:
  [scripts/ue_persona_cloth_cpp_probe.py](../../scripts/ue_persona_cloth_cpp_probe.py)

Data binary sha256:
`690591d48d70ceb9e8b8b53cd818aa2c2a6d322b0dd894107d04bd462d0f1cc5`.
`verified=true` in both JSON files; every per-collection check is true.

## 1. Cloth collections and counts

`UChaosClothAsset::GetClothCollections()` returns a
`TArray<TSharedRef<const FManagedArrayCollection>>`; its index is the LOD
index. The `FCollectionClothConstFacade` read `HasValidRenderData()`,
`HasValidSimulationData()`, pattern counts, array counts and the arrays
themselves. The loaded `has_data` flag is true only for `CA_ARCJ_SHORTS` and
`CA_tt101`.

| ClothAsset | LOD | hasRender | hasSim | hasData | render patterns | render vertices | render faces | sim patterns | sim 2D vertices | sim 3D vertices | sim faces |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CA_ARCJ_SHORTS` | 0 | 1 | 1 | 1 | 1 | 6,032 | 10,648 | 10 | 5,784 | 5,459 | 10,648 |
| `CA_Casual_M_Outfit` | 0 | 1 | 0 | 0 | 4 | 23,324 | 43,638 | 0 | 0 | 0 | 0 |
| `CA_Casual_M_Outfit` | 1 | 1 | 0 | 0 | 4 | 11,662 | 21,189 | 0 | 0 | 0 | 0 |
| `CA_Casual_M_Outfit` | 2 | 1 | 0 | 0 | 4 | 8,163 | 14,571 | 0 | 0 | 0 | 0 |
| `CA_Casual_M_Outfit` | 3 | 1 | 0 | 0 | 4 | 5,831 | 10,189 | 0 | 0 | 0 | 0 |
| `CA_tt101` | 0 | 1 | 1 | 1 | 1 | 5,184 | 6,656 | 7 | 4,518 | 3,474 | 6,656 |
| **Total (6 collections)** | | | | | **18** | **60,196** | **106,891** | **17** | **10,302** | **8,933** | **17,304** |

The 4 `CA_Casual_M_Outfit` LODs have **no simulation data in their stored
collections**: `simPatterns=0`, all sim arrays have count 0, and
`HasValidSimulationData()==false`. This matches the table's `simPatterns=0`
and sim-vertex columns. The Dataflow graph for this asset was exported in
the earlier round, but this probe did not invoke `Build`/Dataflow evaluation;
it reports what the saved collection contains. There is no sim geometry in
the data binary for CASUAL (its 10 sim blocks are count 0).

### Render patterns

`CA_ARCJ_SHORTS` LOD 0: 1 pattern (6,032 vertices / 10,648 faces), material
`.../ARCJ_SHORTS/Materials/ARCJ_SHORTS.ARCJ_SHORTS`.

`CA_tt101` LOD 0: 1 pattern (5,184 / 6,656), material
`.../vivi_tt101/MI_tt101.MI_tt101`.

`CA_Casual_M_Outfit` has 4 patterns in each LOD. At LOD 0 they are:
shirt 8,117 / 15,474 (`MI_M_Casual_Shirt`), pant 8,216 / 15,224
(`MI_M_Casual_Pant`), slipper 3,496 / 6,470 and 3,495 / 6,470
(`MI_Casual_Slippers_Brown` twice). LOD 1–3 keep the same four materials but
a different pattern order; exact per-pattern vertex/face offsets are in the
JSON and manifest (the `render_patterns` arrays contain
`vertex_start_index`, `face_start_index`, counts and material path).

### Simulation patterns

- `CA_ARCJ_SHORTS` LOD 0: 10 sim patterns with 2D counts
  `[783, 783, 1051, 995, 995, 30, 30, 33, 33, 1051]` and face counts
  `[1422, 1422, 1968, 1870, 1870, 32, 32, 32, 32, 1968]`.
- `CA_tt101` LOD 0: 7 sim patterns with 2D counts
  `[2106, 489, 397, 1298, 106, 107, 15]` and face counts
  `[3112, 652, 544, 2012, 160, 160, 16]`.
- Every `sim_patterns[].fabric_index` is **-1** in these assets.
- The full per-pattern `vertex_start_index_2d`, `face_start_index`, counts and
  `fabric_index` live in `sim_patterns` in the JSON/manifest.

## 2. What is in the binary

There are **21 blocks per collection (6 × 21 = 126)**. They are concatenated
in `blocks` order; every block has an explicit byte offset and count in the
manifest, so a consumer should use those rather than reconstructing order.
All values are little-endian.

| Block | Kind (element size) | Count | Meaning |
| --- | --- | --- | --- |
| `render_positions` | `f32x3` (12 B) | render vertices | actual positions |
| `render_normals` | `f32x3` | render vertices | vertex normals |
| `render_tangent_u` / `render_tangent_v` | `f32x3` | render vertices | tangents |
| `render_colors` | `f32x4` (16 B) | render vertices | `FLinearColor` RGBA |
| `render_indices` | `i32x3` (12 B) | render faces | triangles indexing `render_positions` |
| `render_uvs` | `f32x2` (8 B) | total UV components | flattened `FVector2f` UVs, per vertex |
| `render_uv_channel_counts` | `i32` (4 B) | render vertices | number of UV channels for that vertex |
| `render_bone_influence_counts` | `i32` | render vertices | influence count per vertex |
| `render_bone_indices` | `i32` | total render influences | flattened bone indices |
| `render_bone_weights` | `f32` | total render influences | flattened bone weights |
| `sim_positions_3d` | `f32x3` | sim 3D vertices | actual simulation positions |
| `sim_normals` | `f32x3` | sim 3D vertices | simulation normals |
| `sim_indices_3d` | `i32x3` | sim faces | triangles indexing `sim_positions_3d` |
| `sim_positions_2d` | `f32x2` | sim 2D vertices | 2D pattern positions |
| `sim_indices_2d` | `i32x3` | sim faces | triangles indexing `sim_positions_2d` |
| `sim_vertex_3d_lookup` | `i32` | sim 2D vertices | 2D vertex → 3D vertex index |
| `sim_import_vertex_ids` | `i32` | sim 2D vertices | source import vertex id |
| `sim_bone_influence_counts` | `i32` | sim 3D vertices | influence count per 3D vertex |
| `sim_bone_indices` | `i32` | total sim influences | flattened sim bone indices |
| `sim_bone_weights` | `f32` | total sim influences | flattened sim bone weights |

For this run the totals were: **70,564** render UV components, **345,572**
render bone influences, and **45,305** sim bone influences. `render_uv_channel_counts`
is 1 for CA_ARCJ_SHORTS and all four CA_Casual LODs, and 3 for CA_tt101 at
every vertex. Per-vertex influence maxima are 12, 8, 11, 12, 12, 1 across the
six collections, so the flattened form is important.

The manifest's `usage_notes` defines the consumption rules:

- UVs are vertex-order concatenation; use prefix sums of
  `render_uv_channel_counts` to split per vertex.
- Bone arrays similarly use `render_bone_influence_counts` prefix sums for
  render and `sim_bone_influence_counts` prefix sums for sim.
- Face triples index the same collection's positions. All render index
  components were in `[0, render_vertices-1]`, all `sim_indices_3d` in
  `[0, sim3d-1]`, all `sim_indices_2d` in `[0, sim2d-1]`; out-of-range counts
  were 0.
- `sim_vertex_3d_lookup` values were all in `[0, sim3d-1]`.
- Pattern offsets are collection-local; `render_patterns[].vertex_start_index`
  and `.face_start_index` index the render arrays, while sim pattern
  `vertex_start_index_2d`/`face_start_index` index the 2D arrays.

## 3. Verification performed

The validator re-read the 10,138,584-byte binary and checked, for all six
collections:

1. All 21 blocks exist; offsets are contiguous from 0 to EOF with no gaps or
   overlaps; every `byte_size == count × element_size`; every recomputed
   FNV-1a 64 equals the commandlet's per-block `fnv1a64`.
2. Block counts equal `CLOTHCOUNTS`/`RENDER_ARRAYS`/`SIM_ARRAYS`:
   6,032/10,648/…; 5,459/5,784/10,648 for CA_ARCJ; 3,474/4,518/6,656 for
   CA_tt101; render counts as the table; all sim counts are 0 on the four
   CASUAL LODs.
3. Recomputed render position bounds match the commandlet's `RENDER_BOUNDS`
   (and `SIM3D_BOUNDS`/`SIM2D_BOUNDS` for sim-bearing collections) within
   float32 rounding. All render/sim positions are finite.
4. Render index ranges are valid; sim index ranges and lookup range are valid.
5. Sum of `render_uv_channel_counts` equals the flattened UV count and
   `uvComponents`; all counts are 1 (CA_ARCJ/CASUAL) or 3 (CA_tt101).
6. Sum of `render_bone_influence_counts` equals both flattened bone arrays
   and `boneInfluences`; sum of `sim_bone_influence_counts` matches the sim
   arrays. All `renderUvChannelMismatch` / `renderBoneLengthMismatch` /
   `simBoneLengthMismatch` checks from the commandlet are 0.
7. Within every collection the render and sim pattern ranges are contiguous
   from index 0 and their counts sum exactly to the collection's array
   totals (`render_pattern_ranges_cover_arrays`,
   `sim_pattern_ranges_cover_arrays` are true); this makes the pattern
   offsets directly usable to split the global collection arrays.

The top-level `aggregate` and the manifest are generated from the same parsed
records; `verified=true`. `data_bin.sha256` above covers the entire flat file.

## 4. Bounds (from the actual arrays)

| ClothAsset / LOD | render bounds min → max |
| --- | --- |
| `CA_ARCJ_SHORTS` / 0 | `[-16.607697, -13.767396, 79.696945]` → `[16.625401, 9.713597, 106.685051]` |
| `CA_Casual_M_Outfit` / 0 | `[-35.773861, -13.949552, -1.880235]` → `[35.421719, 22.243824, 155.812378]` |
| `CA_Casual_M_Outfit` / 1 | `[-35.771141, -13.873097, -1.858832]` → `[35.420715, 22.225737, 155.808060]` |
| `CA_Casual_M_Outfit` / 2 | `[-35.771141, -13.873097, -1.858832]` → `[35.405594, 22.225407, 155.808060]` |
| `CA_Casual_M_Outfit` / 3 | `[-35.771141, -13.800284, -1.856512]` → `[35.405594, 22.225407, 155.808060]` |
| `CA_tt101` / 0 | `[-14.742610, -10.662021, 112.502182]` → `[14.769514, 13.601081, 148.927872]` |

The union of all render bounds is
`[-35.773861, -13.949552, -1.880235]` → `[35.421719, 22.243824, 155.812378]`.
For the two sim-bearing assets the 3D simulation bounds equal their render
bounds to the shown precision; the 2D sim bounds are CA_ARCJ
`[0.035009, 0.009999] → [0.990000, 0.984225]` and CA_tt101
`[-0.000000, 0.006306] → [0.967114, 0.969668]`.

Raw samples (all `*_RENDER_POSITION 0 0` lines in the raw TSV): CA_ARCJ
`(-4.567099, -7.457693, 106.651344)`, UV0 `(0.123682, 0.926020)`, face 0
`(0, 1, 2)`, sim position `(-4.567099, -7.457693, 106.651352)`; CA_Casual
LOD 0 `(26.158464, -0.600908, 123.119682)`; CA_tt101
`(11.915813, 9.427258, 133.505707)`, UV0 `(0.267473, 0.077114)`.

## 5. ChaosOutfitAsset check

All three `UChaosOutfitAsset` assets loaded (through
`UChaosClothAssetBase` + `GetNumClothSimulationModels`, `GetCollections`):

| Outfit asset | model name | collections | counts vs matched ClothAsset |
| --- | --- | ---: | --- |
| `OA_ARCJ_SHORTS` | `CA_NewChaosClothAsset` | 1 | match |
| `OA_Casual_M_Outfit` | `CA_Casual_M_Outfit` | 4 | match |
| `vivi_tt101` | `CA_tt101` | 1 | match |

The outfit wrappers' collection counts (render/sim vertices, faces, patterns
and flags except `hasData`, which the outfit summary did not print) equal the
corresponding ClothAsset collections. **This is a count comparison, not a
geometry hash comparison.** The outfit assets were not dumped separately; the
same geometry is already in the ClothAsset bundle. The model name for
OA_ARCJ_SHORTS is `CA_NewChaosClothAsset`, not `CA_ARCJ_SHORTS` (consistent
with the earlier T3D finding).

## 6. Build / load notes (exact issues)

The probe reuses the prior UBT workaround (startup-hook trace, `-Session=local`,
`-UBARootDir=/tmp/mhpkg_uba_root`, `-NoUBA`, no log). One additional issue:

- With `ClothCppProbe` at `LoadingPhase: "Default"` the engine could not load
  the module: *The game module 'ClothCppProbe' could not be loaded* (OS loader
  failure). The project's game modules load in Default before the enabled
  ChaosClothAsset/ChaosOutfitAsset plugin modules, and the ChaosClothAsset
  plugin modules were not yet in the loaded-module log. Changing the module
  to `PostEngineInit` loaded the module but `-run=ClothCppProbe` failed with
  `ClothCppProbeCommandlet looked like a commandlet, but we could not find the
  class` (the lookup happens before that phase). **`PostDefault` works**:
  plugin modules are loaded first and the commandlet class is registered.

The ClothCppProbe module depends on `ChaosClothAssetEngine`, `ChaosClothAsset`
and `ChaosOutfitAssetEngine`; the test project enabled the `ChaosClothAsset`
and `ChaosOutfitAsset` plugins. The final build was `Result: Succeeded`,
4.69 s (2 actions), with one harmless deprecation warning from calling
`GetClothCollections()` on a non-const pointer. The run took 0.85 s and peaked
at 1917 MB. `UnrealEditor-Cmd` exits 1 after the commandlet prints `DONE 1`:
its summary has 5 errors (1 local-DDC cache-graph error plus 4
`Skeletal mesh of 12 bone influences requires unlimited bone influence mode`
messages) and 6 warnings. The commandlet returned 0.

The C++ probe had a warm-up `LoadObject` before its main loop
(`WARMUP ... 1`), reusing the protective pattern discovered during the groom
C++ round; no first-asset lookup failure occurred.

## 7. Limits / remaining gaps

- `CA_Casual_M_Outfit` has **no sim mesh in its saved collections**
  (`hasSim=0` for all 4 LODs); its 10 sim block entries exist but all count 0.
  We did not run `Build`/Dataflow to generate one.
- We dumped render geometry attributes listed in §2, not every collection
  attribute: no seam/fabric/weight-map/selection/morph/deformer-barycentric
  arrays. Render deformer weights and bone weights *are* included (bone
  weights); sim bone weights are included too. Materials are recorded as
  paths, not material objects/textures.
- No render / import / runtime simulation was performed. These are saved
  asset arrays only.
- `sim_patterns[].fabric_index == -1` and `CA_Casual`'s absent sim data are
  reported as observed; why fabric index is -1 is not investigated.
- Outfit collections were compared by counts only, not per-vertex hashes.

## 8. Disk / temp

`data.bin` is 10.14 MB (cap was ~500 MB); manifest 51 KB; main JSON 75 KB;
raw TSV 22 KB; text 3.8 KB. The temp project intermediate stayed in
`/tmp/mc_tina_ue` (same build tree as the groom round); no large temporary
copy was created this round. `/tmp` had ~28 GB free at the start and ~28 GB
after the run (other agents/system also changing it). The data file is the
only large kept artifact. Prior groom outputs were untouched.

## 9. Reproduction

1. Copy `ClothCppProbe` and target files from
   [scripts/ue_persona_cloth_cpp_probe_src/](../../scripts/ue_persona_cloth_cpp_probe_src/)
   into `/tmp/mc_tina_ue`, enable `ChaosClothAsset` + `ChaosOutfitAsset`
   plugins, and set the module's `LoadingPhase` to `PostDefault`.
2. Build with the same hook/UBT flags as the groom round (see that README).
3. Run `ClothCppProbe` with `-Out`, `-AssetList`, `-OutfitList`, `-DataBin`
   as shown in the cloth source README.
4. Run `python3 scripts/ue_persona_cloth_cpp_probe.py`; it parses, validates
   all 126 blocks, and regenerates the JSON, TXT and manifest.

The C++ code only reads the ClothAsset and OutfitAsset collections; it does
not call `Build`, `SetClothCollections` or any mutating API and it never saves
the source assets.
