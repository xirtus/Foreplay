# MC Tina `.mhpkg`: groom, card, outfit and cloth export findings (UE 5.9)

This is the export/payload follow-up to
[mhpkg-groom-outfit-findings.md](mhpkg-groom-outfit-findings.md). That study
read authoring metadata through UE Python reflection. This one asks whether
Unreal's export API can produce **actual geometry or buffer data** from the same
read-only staged project.

- Run: `2026-12-20T06:30:59Z` to `06:31:31Z`, UE `5.9.0-61469031+++UE5+Release-5.9`.
- Probe: [ue_persona_mhpkg_groom_export_probe.py](../../scripts/ue_persona_mhpkg_groom_export_probe.py)
- Results: [persona-mc-tina-groom-export.json](../../port_mounts/persona-mc-tina-groom-export.json)
  and [persona-mc-tina-groom-export.txt](../../port_mounts/persona-mc-tina-groom-export.txt).
- Full captured ObjectExporterT3D text for the nine target assets and the
  external Dataflow assets: [persona-mc-tina-groom-export-t3d.txt](../../port_mounts/persona-mc-tina-groom-export-t3d.txt)
  (458,919 bytes).
- Assets loaded: **9 / 9** (3 `GroomAsset`, 3 `ChaosOutfitAsset`,
  3 `ChaosClothAsset`). No project asset, Rust file or Cargo file was modified.

The probe tried Unreal's own export API first; it did not bulk-export the
package. Temporary output was 19,862,139 bytes (18.94 MiB) total and was
deleted before the script exited. No Persona import or render was performed.

## 1. Observed results

### 1.1 Export API surface and what succeeded

The Python surface lists **51** `unreal.Exporter` subclasses in this UE 5.9
build. None has `SupportedClass` equal to `GroomAsset`, `ChaosClothAsset` or
`ChaosOutfitAsset`, and no exporter name contains `Groom`, `Cloth` or
`Outfit`. `ObjectExporterT3D` has `SupportedClass=/Script/CoreUObject.Object`
and is the only exporter that accepted these objects.

For the first asset of each class, `unreal.AssetExportTask` +
`unreal.Exporter.run_asset_export_task` was tried with extensions `.t3d`,
`.json`, `.obj`, `.fbx`, `.abc`, `.usda`, `.gltf` and `.glb`. The result was
the same shape for the GroomAsset, ChaosOutfitAsset and ChaosClothAsset
representatives:

| Extension | Result on a GroomAsset / ChaosOutfitAsset / ChaosClothAsset | Message |
| --- | --- | --- |
| `.t3d` | **success** | none (ObjectExporterT3D) |
| `.json`, `.obj`, `.fbx`, `.abc`, `.usda`, `.gltf`, `.glb` | false, no file | `No <ext> exporter found for <Class> <object path>` |

The other six target assets were exported only to `.t3d`. The raw T3D file
sizes (bytes) were:

| Asset (class) | T3D bytes | DataflowEdNode | DataflowSubGraph | comment nodes |
| --- | ---: | ---: | ---: | ---: |
| `Hair_L_HighPonytail` (GroomAsset) | 16,361 | 0 | 0 | 0 |
| `Hair_M_UpdoDutchBraid` (GroomAsset) | 15,721 | 0 | 0 | 0 |
| `G_Hair_F_Ponytail_MessyWavy_01` (GroomAsset) | 5,571 | 0 | 0 | 0 |
| `OA_ARCJ_SHORTS` (ChaosOutfitAsset) | 99,886 | 33 | 4 | 1 |
| `OA_Casual_M_Outfit` (ChaosOutfitAsset) | 12,261 | 0 (external graph) | — | — |
| `vivi_tt101` (ChaosOutfitAsset) | 97,923 | 33 | 4 | 1 |
| `CA_ARCJ_SHORTS` (ChaosClothAsset) | 5,002 | 2 | 0 | 0 |
| `CA_Casual_M_Outfit` (ChaosClothAsset) | 5,809 | 0 (external graph) | — | — |
| `CA_tt101` (ChaosClothAsset) | 66,110 | 16 | 0 | 0 |

`OA_Casual_M_Outfit` and `CA_Casual_M_Outfit` reference two separate external
Dataflow assets. Exporting those gives the real graph counts:

| External Dataflow asset | referenced by | T3D bytes | DataflowEdNode | DataflowSubGraph |
| --- | --- | ---: | ---: | ---: |
| `/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/DF_Casual_M_Outfit` | `OA_Casual_M_Outfit` | 97,599 | 33 | 4 |
| `/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/ClothAsset/DF_Casual_M_Outfit` | `CA_Casual_M_Outfit` | 36,580 | 11 | 0 |

A non-zero dataflow-node count is **not** a simulation-mesh count. It is
authoring-graph structure. The T3D node-name lists are in the JSON; examples
are the 16-node `CA_tt101` graph (including `SimulationSolverConfig LOD0`,
`SetPhysicsAsset`, `SkeletalMeshImport`, `WeightMap_MaxDistance`) and the
11-node male cloth graph (`Remesh_LOD1`–`LOD3`, `SMI_Pant`, `SMI_Shoe_L`,
`SMI_Shoe_R`, `SMI_TShirt`, `TransferSkinWeights`, `MergeClothCollections`).
These names are observed; they are not a count of simulation meshes.

`UnrealEditor-Cmd` exited status 1 after printing `MHPKG_GROOM_EXPORT_PROBE done`
(it logged `Failure - 5 error(s), 27 warning(s)` in the same load-warning
class documented in the previous findings, including the 12-bone-influence
skeletal-mesh warnings). The script had already completed all 9 assets and
wrote its JSON/TXT/T3D files.

### 1.2 GroomAsset: strand/guide buffers were not reachable

For all three GroomAssets:

- `get_editor_property("hair_groups_platform_data")` fails with
  `GroomAsset: Failed to find property 'hair_groups_platform_data' ...
  on 'GroomAsset'` (the 5.9 header no longer declares this member as a
  `UPROPERTY`).
- No Python-visible methods were found for `get_hair_groups_platform_data`,
  `get_hair_description`, `get_hair_description_groups`,
  `load_hair_description` or `get_hair_groups_info`.
- The successful `.t3d` text export contains the 12 top-level GroomAsset
  property names (`HairGroupsInfo`, `HairGroupsLOD`, `HairGroupsCards`,
  `HairGroupsMeshes`, `HairGroupsMaterials`, `HairGroupsRendering`,
  `HairGroupsPhysics`, `HairGroupsInterpolation`, `DataflowSettings`,
  `AssetImportData`, `EffectiveLODBias`, `EnableGlobalInterpolation`) and
  **does not contain** `HairGroupsPlatformData`, `HairDescriptionBulkData` or
  `FHairStrandsBulkData` tokens.
- There is therefore no strand position, guide point or per-LOD point count in
  the export result. The GroomAsset T3D text is a property dump, not a geometry
  export.

**Engine-source context (read from the local UE 5.9 headers, not a runtime
observation):**

- `GroomAsset.h` declares a private
  `TUniquePtr<FHairDescriptionBulkData> HairDescriptionBulkData[2]` and public
  C++ accessors `GetHairDescription()`, `LoadHairDescription(EHairDescriptionType)`,
  `GetHairDescriptionGroups()` and `GetHairGroupsPlatformData()` (the last
  returns `TArray<FHairGroupPlatformData>` with strand/guide/card bulk data).
- `GroomAsset.cpp::Serialize` follows the editor path for this uncooked asset:
  it serializes `HairDescriptionBulkData[Source]` (and `[Edit]` when present)
  through `FHairDescriptionBulkData::Serialize` → `FEditorBulkData` payload →
  `FHairDescription::Serialize`. Only when editor data is stripped (cooked) does
  it call `InternalSerializePlatformDatas(Ar, this, GetHairGroupsPlatformData())`.
- `FHairDescriptionBulkData::LoadHairDescription` uses
  `UE::Serialization::FEditorBulkDataReader` plus
  `FHairDescription::Serialize` and a `FHairDescriptionVersion` (custom
  versions / UE version / licensee version). `FHairDescription` stores
  `TAttributesSet<FVertexID>`, `TAttributesSet<FStrandID>` and
  `TAttributesSet<FGroomID>` attribute sets plus `int32 NumVertices` and
  `int32 NumStrands`.

### 1.3 Card/helmet StaticMesh geometry was readable and exportable

All 25 `hair_groups_cards` and 9 `hair_groups_meshes` source entries were
visited. 20 card entries + 6 helmet entries have a non-null `imported_mesh` and
loaded as `StaticMesh`; the 8 null entries are the MessyWavy cards (5) and
helmets (3).

For all 26 loaded meshes: `get_num_lods() == 1`,
`get_num_sections(0) == 1` and `get_num_nanite_triangles() == 0`.
Actual `StaticMesh` counts (`get_num_vertices(0)` / `get_num_triangles(0)`):

| Groom | card entries | card vertices | card triangles | helmet entries | helmet vertices | helmet triangles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hair_L_HighPonytail` | 10 | 150,161 | 118,731 | 3 | 1,039 | 1,623 |
| `Hair_M_UpdoDutchBraid` | 10 | 145,489 | 142,876 | 3 | 1,103 | 1,628 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 0 (5 null) | — | — | 0 (3 null) | — | — |
| **Total loaded** | **20** | **295,650** | **261,607** | **6** | **2,142** | **3,251** |

The `HairGroupCardsInfo.num_card_vertices` authoring count equals the real
StaticMesh vertex count for 11 of the 20 loaded card meshes. The other 9 differ
(`StaticMesh get_num_vertices(0)` minus `cards_info`):

| Groom | group | LOD | StaticMesh vertices | cards_info vertices | delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hair_L_HighPonytail` | 0 | 1 | 28,688 | 28,684 | +4 |
| `Hair_L_HighPonytail` | 0 | 4 | 6,454 | 6,452 | +2 |
| `Hair_M_UpdoDutchBraid` | 1 | 0 | 44,716 | 45,113 | −397 |
| `Hair_M_UpdoDutchBraid` | 1 | 1 | 31,144 | 31,155 | −11 |
| `Hair_M_UpdoDutchBraid` | 0 | 2 | 5,714 | 5,756 | −42 |
| `Hair_M_UpdoDutchBraid` | 0 | 3 | 4,071 | 4,065 | +6 |
| `Hair_M_UpdoDutchBraid` | 1 | 3 | 8,236 | 8,240 | −4 |
| `Hair_M_UpdoDutchBraid` | 0 | 4 | 2,546 | 2,545 | +1 |
| `Hair_M_UpdoDutchBraid` | 1 | 4 | 4,432 | 4,403 | +29 |

All 26 loaded meshes have `bounds` (`BoxSphereBounds`) and `bounding_box`
values in the JSON. The union of the 20 card bounding boxes is
min `[-9.734802, -20.304810, 121.226036]` / max
`[10.280619, 10.289251, 162.072418]`; the 6 helmets union is
min `[-8.973468, -18.317263, 121.316559]` / max
`[8.782892, 9.911200, 161.989471]`. These are UE coordinates.

#### Representative card LOD0: actual geometry via MeshDescription and OBJ

The representative is the first non-null `hair_groups_cards[0].imported_mesh`
in manifest order: `Hair_L_HighPonytail_CardsMesh_Group0_LOD0`.

- Reflection: `num_lods=1`, `num_sections(0)=1`, `num_vertices(0)=35,632`,
  `num_triangles(0)=28,098`, `num_nanite_triangles=0`.
  `get_bounds()` origin `[0.272908, 0.063390, 150.026688]`, box extent
  `[10.007710, 10.225861, 12.010178]`, sphere radius `14.513504`.
  `get_bounding_box()` min `[-9.734802, -10.162471, 138.016510]`, max
  `[10.280619, 10.289251, 162.036865]`, `is_valid=True`.
- `mesh.get_static_mesh_description(0)` returns a `StaticMeshDescription`
  with `get_vertex_count()=35,632`, `get_triangle_count()=28,098`,
  `get_vertex_instance_count()=84,294`, `get_polygon_count()=28,098`.
  Reading `get_vertex_position(unreal.VertexID(i))` for **every** vertex
  (`35,632` calls, all succeeded, 0 errors) produced min
  `[-9.73480224609375, -10.162470817565918, 138.01651000976562]` / max
  `[10.280618667602539, 10.289251327514648, 162.036865234375]`, exactly the
  `get_bounding_box` values (`max_abs_diff=0.0`). First vertex is
  `[0.050758, 8.318073, 156.833633]`. The sha256 of the vertex positions packed
  as little-endian float32 in VertexID order is
  `df55ba2b731a261156cc0b13c0a5971951eeed27f96802d661049a7af799cd51`.
  A sampled UV (`get_vertex_instance_uv(VertexInstanceID(0), 0)`) is
  `(0.04296875, 0.7998046875)`.
- AssetExportTask `.obj` succeeded. The main file (5,721,058 bytes, sha256
  `d5d1a428a615fec3bc11a533fc5335200a0c1463fba9457b363426767f9b7ef5`) has
  84,294 `v` lines, **35,632 distinct positions** (equal to
  `get_num_vertices(0)`), 84,294 `vt` lines, 0 `vn` lines and 28,098 `f`
  lines (equal to `get_num_triangles(0)`). UE's OBJ writes one position per
  triangle corner; it is not a 84,294-vertex mesh. Its axis-ordered bounds
  (`min [-9.734802, 138.016510, -10.162471]`, `max [10.280619, 162.036865,
  10.289251]`) are the same numbers as the UE box permuted `(x,z,y)`.
- The OBJ exporter automatically wrote `_UV1.obj` (5,917,663 bytes) and
  `_Internal.obj` (4,803,271 bytes) beside the main file. A `.fbx` export also
  succeeded: 3,050,608 bytes, begins with the ASCII signature
  `Kaydara FBX Binary`. These auxiliary files were in the temp directory and
  were deleted with it.
- Not used as evidence: `get_triangle_vertices(unreal.TriangleID(0))` returned
  six VertexID values including negative/huge numbers in this run, so that
  particular sample was not trusted. Triangle count is corroborated by the
  OBJ `f` line count and `get_num_triangles(0)`.

### 1.4 T3D exposes the C++-protected outfit pieces and bodies

Python `get_editor_property` refused `ChaosOutfitAsset.pieces` / `.bodies` /
`.outfit`. The T3D text export includes all of them. The outfit records now
have real piece names, piece GUIDs and body meshes:

| Outfit | Pieces | piece `Name` | piece `AssetGuid` | `Bodies[0]` |
| --- | ---: | --- | --- | --- |
| `OA_ARCJ_SHORTS` | 1 | `CA_NewChaosClothAsset` | `A72CF68146A28A4C38C0828B489877A8` | `.../OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody.NewMetaHumanCharacter_FullBody` |
| `OA_Casual_M_Outfit` | 1 | `CA_Casual_M_Outfit` | `4049C8F84FAA4F663092BB8C286DA3F6` | `.../Common/SourceBodies/SK_Metahuman_Tall_Normal_Male.SK_Metahuman_Tall_Normal_Male` |
| `vivi_tt101` | 1 | `CA_tt101` | `E3B091764BE8022725EFC8996E5348E0` | `.../Core/SKM_preview.SKM_preview` |

Each piece `AssetGuid` equals the corresponding `ChaosClothAsset`'s top-level
`AssetGuid` (`CA_ARCJ_SHORTS`, `CA_Casual_M_Outfit`, `CA_tt101`). The first
piece name is **not** simply the cloth asset name for `OA_ARCJ_SHORTS`; use the
piece record rather than inferring it from the filename.

The `Pieces`/`Bodies` lines are also present inside the inlined `ChaosOutfit`
subobject, so the parser deduplicates by index (the JSON stores the deduped
list and the occurrence count). `OutfitCollection=()` is the full value text
exporter can emit for the `FManagedArrayCollection`; it does **not** mean the
collection is empty, it means no collection payload was serialized. The
`ClothCollections` string appears only in Dataflow pin metadata, not as a
top-level property. No cloth collection, simulation mesh buffer or vertex data
was exported for any outfit/cloth asset.

### 1.5 Disk accounting and cleanup

- The probe's own temporary export directory `/tmp/mhpkg_groom_export_probe`
  held **19,862,139 bytes** at its peak (nine Groom/outfit/cloth T3D files, one
  external-DF T3D pair, the representative card OBJ + its `_UV1`/`_Internal`
  helpers, its T3D and its FBX). `temp_exports.cleaned=true`; the directory was
  removed before the process exited.
- The script's `shutil.disk_usage('/tmp')` snapshots in the JSON are:
  before `free=11,090,341,888` B, after exports `free=10,059,898,880` B,
  after cleanup `free=10,079,846,400` B (cleanup recovered 19,947,520 B).
- Shell `df -k /tmp` read `Avail 11,349,980 KiB` before the run and
  `10,008,448 KiB` after. Other agents were writing and freeing large
  directories in `/tmp` concurrently during this session, so the multi-hundred
  MB system-wide delta is not attributable to this probe. The probe-owned
  footprint is the 19,862,139 bytes above, all removed. The earlier
  exploratory export directory (`/tmp/mhpkg_groom_export_explore`, 38.5 MB)
  was also removed before the final run.
- No exported OBJ/FBX/T3D remains in `/tmp`; the only surviving copy of the T3D
  text is the deliberate 458,919-byte
  [t3d evidence file](../../port_mounts/persona-mc-tina-groom-export-t3d.txt).

## 2. Suggested next steps (suggestions, not observed facts)

1. **For actual groom strand/guide data, use a C++ editor utility, not Python.**
   A small editor-only C++ module or commandlet can call
   `UGroomAsset::LoadHairDescription(EHairDescriptionType::Source)` /
   `GetHairDescription()` and read `FHairDescription`'s vertex/strand/groom
   attribute sets (`GetNumVertices`, `GetNumStrands`, `VertexAttributes`,
   `StrandAttributes`, `GroomAttributes`). For the cooked/runtime form, call
   `GetHairGroupsPlatformData()` / `GetHairGroupsResources()` and read the
   `FHairGroupPlatformData` strand, guide and card `BulkData` members. This
   follows the same serialization the engine uses and avoids reverse
   engineering the UAsset payload.
2. **If the work must stay binary/offline, the parser needs two layers.**
   (a) UAsset: locate the GroomAsset export and consume the uncompiled
   `UGroomAsset::Serialize` layout after the UObject properties; in editor data
   the two `FHairDescriptionBulkData` members are `FEditorBulkData` payloads
   whose bytes are `FHairDescription::Serialize` output, not UPROPERTY-tagged
   fields. (b) Payload: apply the `FHairDescriptionVersion` custom versions and
   parse the vertex/strand/groom attribute sets and counts described in
   `HairDescription.h`. The cooked branch instead uses
   `InternalSerializePlatformDatas` / `FHairGroupPlatformData` bulk data. This
   is substantially more work than the C++ route and is untested here.
3. **For card fallback geometry, prefer the live StaticMesh API.**
   `get_num_vertices(lod)`, `get_num_triangles(lod)`, `get_bounds()` and
   `get_bounding_box()` on `StaticMesh` are readable from Python;
   `get_static_mesh_description(lod)` exposes actual vertex positions through
   `get_vertex_position(VertexID)`. The 9 `cards_info`/StaticMesh vertex-count
   mismatches above mean the importer should use the StaticMesh counts as the
   geometry truth and treat `cards_info` as an authoring hint (or record the
   delta rather than silently reconciling it).
4. **For outfit piece names/bodies without C++, T3D is a working evidence
   path.** It revealed `Pieces[0].Name`, `.AssetGuid` and `Bodies[0]`, which
   Python refuses. T3D text is not a runtime loader and carries no collection
   payload; use it as a temporary cross-check, or add C++ accessors that mirror
   the fields (T3D proved the data is present in the object).
5. **Cloth simulation meshes still need C++ collection access.**
   `ChaosClothAsset` exposes `GetCollections()` / `GetClothSimulationModel()` in
   C++ but those are not Python-callable. T3D gives the Dataflow graph shape
   (including the external male graphs) and asset bounds but no `FManagedArrayCollection`
   contents. A C++ path should read the collection attributes / simulation
   model after load rather than treating Dataflow node names as mesh counts.
6. **Keep the missing optional groom items unresolved.** This export run did
   not add the missing Eyebrows/Eyelashes grooms; the previous probe's two
   missing slot warnings remain applicable. Do not present these exported
   assets as a complete character.

## 3. Reproduction

From the staged UE 5.9 project:

```sh
cd /tmp/mc_tina_ue
MHPKG_GROOM_EXPORT_JSON="$REPO/port_mounts/persona-mc-tina-groom-export.json" \
MHPKG_GROOM_EXPORT_TXT="$REPO/port_mounts/persona-mc-tina-groom-export.txt" \
MHPKG_GROOM_EXPORT_T3D_TXT="$REPO/port_mounts/persona-mc-tina-groom-export-t3d.txt" \
/path/to/UnrealEditor-Cmd /tmp/mc_tina_ue/mc_tina.uproject \
  -run=pythonscript -Script="$REPO/scripts/ue_persona_mhpkg_groom_export_probe.py" \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -DDC-ForceMemoryCache
```

The default temporary folder is `/tmp/mhpkg_groom_export_probe` and is removed
after parsing. Set `MHPKG_GROOM_EXPORT_KEEP_TMP=1` to keep it for inspection.
`MHPKG_GROOM_EXPORT_MANIFEST` and `MHPKG_GROOM_EXPORT_ASSETS` provide the
manifest or explicit package-path inputs; all other paths are in the script
docstring. No previous finding file or prior probe output was modified by this
round.
