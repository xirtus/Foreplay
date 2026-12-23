# MC Tina `.mhpkg`: groom, binding, outfit and cloth findings (UE 5.9 reflection)

This is a read-only UE 5.9 reflection study of the twelve groom / outfit assets in
the local MC Tina package. It is the follow-up to
[mhpkg-mc-tina.md](mhpkg-mc-tina.md), whose UAsset class summary showed that the
package contains three `GroomAsset`, three `GroomBindingAsset`, three
`ChaosOutfitAsset` and three `ChaosClothAsset` packages even though the manifest
counters are zero.

- Run: `2026-12-20T05:17:22Z`, `5.9.0-61469031+++UE5+Release-5.9`.
- Probe: [ue_persona_mhpkg_groom_outfit_probe.py](../../scripts/ue_persona_mhpkg_groom_outfit_probe.py)
- Full observed values and evidence: [persona-mc-tina-groom-outfit.json](../../port_mounts/persona-mc-tina-groom-outfit.json)
  and its generated plain-text view
  [persona-mc-tina-groom-outfit.txt](../../port_mounts/persona-mc-tina-groom-outfit.txt).
- Asset inventory and class selection:
  [persona-mc-tina-inspection.json](../../port_mounts/persona-mc-tina-inspection.json).
- Staged project: `/tmp/mc_tina_ue` (read-only symlinks into `/tmp/mc_tina_stage`).
- All **12 / 12** selected packages loaded: 3 `GroomAsset`, 3
  `GroomBindingAsset`, 3 `ChaosOutfitAsset`, 3 `ChaosClothAsset`.

**No strands were imported, no Persona data was built, and no mesh was rendered
by this probe.** Everything below is authoring metadata reported by Unreal's
Python reflection API (`EditorAssetLibrary.load_asset`, `get_editor_property`,
`export_text`) and Unreal's own log. Counts are read values, not measurements
of geometry imported into Persona. `export_text` strings and the exact errors
from refused property reads are retained in the JSON.

`dir(asset)` was not a complete property list: it returned 41 public names for a
`GroomAsset`, 40 for `GroomBindingAsset`, 36 for `ChaosOutfitAsset` and 38 for
`ChaosClothAsset`, and omitted properties such as `hair_groups_info` that
`get_editor_property` accepts. The probe therefore uses an explicit candidate
list (documented in the script) and stores `dir_names` plus every failed read
in each asset record. It also stores the full struct `export_text` strings
because several UE 5.9 struct `to_dict()` calls returned `{}`.

## 1. What the payload exposes (observed)

### 1.1 GroomAsset: hair groups, guides, curves and vertices

Per-asset totals over `hair_groups_info` (all three assets):

| GroomAsset object | Hair groups | Curves | Guides | Curve vertices | Guide vertices | MaxCurveLength |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hair_L_HighPonytail` | 2 | 99,493 | 1,578 | 2,722,045 | 34,991 | 41.663616 |
| `Hair_M_UpdoDutchBraid` | 2 | 111,704 | 1,087 | 5,759,437 | 54,911 | 58.575970 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 1 | 67,290 | 715 | 3,173,202 | 9,279 | 42.686440 |
| **Total across the three assets** | **5** | **278,487** | **3,380** | **11,654,684** | **99,181** | — |

`MaxCurveLength` is the struct field's own float value; its unit is not stated
by the reflected member, so it is reported unscaled. Per-group values:

| GroomAsset object | `group_name` | `num_curves` | `num_guides` | `num_curve_vertices` | `num_guide_vertices` | `max_curve_length` | `interpolation_distance` | `hair_to_guide_density` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `Hair_L_HighPonytail` | `0` | 80,506 | 1,207 | 1,988,213 | 28,575 | 23.669504 | PARAMETRIC | 0.015 |
| `Hair_L_HighPonytail` | `1` | 18,987 | 371 | 733,832 | 6,416 | 41.663616 | PARAMETRIC | 0.1 |
| `Hair_M_UpdoDutchBraid` | `0_braid` | 20,675 | 200 | 2,918,955 | 27,803 | 58.575970 | DISTANCE | 0.1 |
| `Hair_M_UpdoDutchBraid` | `1_pulled_hair` | 91,029 | 887 | 2,840,482 | 27,108 | 24.263258 | PARAMETRIC | 0.1 |
| `G_Hair_F_Ponytail_MessyWavy_01` | `Group_0` | 67,290 | 715 | 3,173,202 | 9,279 | 42.686440 | PARAMETRIC | 0.1 |

Per group: `is_visible=True`; `group_id` equals `group_index` (0 and 1 for the
two-group assets, 0 for MessyWavy); `max_curve_length` is listed in the table.
Every group also carries `Flags` and `LODInfos` in `export_text`: `Flags=0` for
all five groups, and `LODInfos=` is empty for all five groups. These two fields
could not be read as properties (see section 1.7).

### 1.2 GroomAsset: LOD settings are explicit per group

All three grooms have **8 LOD entries for every group** (40 entries over 5
groups). Every group uses the same geometry ladder and the same `screen_size` /
`angular_threshold` ladder:

| LOD | `screen_size` | `angular_threshold` | `geometry_type` |
| ---: | ---: | ---: | --- |
| 0 | 1.0 | 1.0 | STRANDS |
| 1 | 0.5 | 2.0 | STRANDS |
| 2 | 0.25 | 4.0 | CARDS |
| 3 | 0.125 | 8.0 | CARDS |
| 4 | 0.0625 | 16.0 | CARDS |
| 5 | 0.03125 | 32.0 | MESHES |
| 6 | 0.015625 | 64.0 | MESHES |
| 7 | 0.0078125 | 128.0 | MESHES |

Across the 40 entries that is **10 STRANDS, 15 CARDS, 15 MESHES**.
`binding_type` is `SKINNING` for every entry and `thickness_scale` is 1.0 except
for LOD 1 of the two HighPonytail groups and LOD 1 of the Updo `0_braid` group,
where it is 1.1. Per-group differences:

| GroomAsset | group | `visible=False` LODs | `simulation=DISABLE` LODs | `global_interpolation=ENABLE` LODs |
| --- | --- | --- | --- | --- |
| `Hair_L_HighPonytail` | 0 | none | 3–7 | 5–7 |
| `Hair_L_HighPonytail` | 1 | 5–7 | 3–7 | none (all AUTO) |
| `Hair_M_UpdoDutchBraid` | 0_braid | 5–7 | 3–7 | 5–7 |
| `Hair_M_UpdoDutchBraid` | 1_pulled_hair | none | 3–7 | none (all AUTO) |
| `G_Hair_F_Ponytail_MessyWavy_01` | Group_0 | none | none (all AUTO) | none (all AUTO) |

`curve_decimation` and `vertex_decimation` for LOD 0–7, rounded to six decimals
(exact floats are in the JSON):

```text
Hair_L_HighPonytail       0      cd=vd=[1, 0.7, 0.35, 0.175, 0.0875, 0.04375, 0.021875, 0.010937]
Hair_L_HighPonytail       1      cd=vd=[1, 0.7, 0.35, 0.175, 0.0875, 0.04375, 0.021875, 0.010937]
Hair_M_UpdoDutchBraid     0_braid  cd=[1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.007812]
                                   vd=[1, 0.7, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.007812]
Hair_M_UpdoDutchBraid     1_pulled_hair cd=vd=[1, 0.7, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.007812]
G_Hair_F_Ponytail_MessyWavy_01 Group_0 cd=vd=[1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.007812]
```

The same global values are present on all three grooms:
`enable_global_interpolation=True`, `enable_simulation_cache=False`,
`hair_interpolation_type=SMOOTH_TRANSFORM`, `lod_mode=DEFAULT`,
`auto_lod_bias=0.0`, `min_lod.default=0`,
`disable_below_min_lod_stripping.default=False`, and
`rigged_skeletal_mesh=None`. Every group has `auto_lod_bias=0.0` and
`decimation_settings.curve_decimation=vertex_decimation=1.0`.

Interpolation is per group and uses `guide_type=IMPORTED` for all five groups;
`interpolation_quality=HIGH`, `rigged_guide_num_curves=10`,
`rigged_guide_num_points=4`, `randomize_guide=False` and
`use_unique_guide=False` in every group. The density and distance differences
are the two columns in the per-group table above.

### 1.3 GroomAsset: card / mesh source descriptions, materials and physics

The source-description arrays are present, but their values differ materially
between the three grooms:

| GroomAsset | `hair_groups_cards` entries | `cards_info` totals (NumCards / NumCardVertices) | null `imported_mesh` | textures per entry | `hair_groups_meshes` entries | null mesh `imported_mesh` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `Hair_L_HighPonytail` | 10 (group 0 + 1, LOD 0–4 each) | 15,712 / 150,155 | 0 | 3 slots, 2 non-null; layout 2 | 3 (group 0, LOD 5–7) | 0 |
| `Hair_M_UpdoDutchBraid` | 10 (groups 0 and 1 interleaved, LOD 0–4 each) | 5,131 / 145,907 | 0 | 3 slots, 2 non-null; layout 2 | 3 (group 1, LOD 5–7) | 0 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 5 (group 0, LOD 0–4) | 0 / 0 | 5 | 3 slots, 0 non-null; layout 2 | 3 (group 0, LOD 5–7) | 3 |

- Where present, `imported_mesh` is a `StaticMesh` reference (`..._CardsMesh_Group0_LOD0`
  and similar for cards; `..._Helmet_LOD5`–`LOD7` for meshes), and the two
  non-null card textures are the groom's Tangent and Attribute atlas assets
  (the exact names vary; the Updo assets use `..._CardsAtlas_Attribute` while
  the HighPonytail assets spell it `..._CardsAltas_Attribute`). Only 2 of the 3
  texture slots are non-null for those entries.
- Card `guide_type` is not uniform: all HighPonytail and MessyWavy card entries
  are `GENERATED`; Updo group 0 (LOD 0–4) entries are `GUIDE_BASED` and Updo
  group 1 entries are `GENERATED`.
- `HairGroupsCardsSourceDescription.material_slot_name` and `invert_uv` could
  not be read by property name in this build; their values are nevertheless in
  the per-entry `export_text` (for example `MaterialSlotName="MI_Hair_Cards"`).
- For `G_Hair_F_Ponytail_MessyWavy_01` the arrays are present but every
  `imported_mesh` is `None`, every `cards_info.num_cards` /
  `num_card_vertices` is 0, and all three texture slots are null. **This is an
  absent source description as exposed by the API; it is not evidence that the
  asset has no hair cards.**
- Each groom exposes three `hair_groups_materials` entries whose slots are
  `MI_Hair`, `MI_Hair_Cards` and `MI_Hair_Helmet` (the order of the last two is
  swapped on the Updo asset); each slot resolves to a local
  `MaterialInstanceConstant`.
- `hair_groups_physics` has one entry per group. `enable_simulation` is false
  for HighPonytail group 0 and both Updo groups, and true for HighPonytail group
  1 and MessyWavy group 0. All use the `ANGULAR_SPRINGS` solver;
  HighPonytail group 1 has `sub_steps=10`, `iteration_count=30`, the others 5/5.
  `enable_deformation=False` everywhere.
- `hair_groups_rendering` has one entry per group: `hair_width` is 0.0125 for
  HighPonytail (override true), 0.01 for Updo (override true) and 0.01 for
  MessyWavy (override false); root scale is 1.0, and HighPonytail group 1 has
  tip scale 1.5 (the others 1.0). These are rendering settings, not geometry
  counts.

Groom-side `dataflow_settings.export_text` references an external graph for two
grooms: `DF_Hair_L_HighPonytail` and `DF_Hair_M_UpdoDutchBraid`, terminal
`GroomAssetTerminal`. `G_Hair_F_Ponytail_MessyWavy_01` has `DataflowAsset=None`
with the same terminal name. These paths were read from the struct's
`export_text`.

### 1.4 GroomBindingAsset: target/source mesh and interpolation

All three bindings load and point at their matching groom. In all three,
`source_skeletal_mesh` and `target_skeletal_mesh` are the **same** object
(`.../<Groom>/GroomMesh/SKM_MH_Groom_Head.SKM_MH_Groom_Head`),
`groom_binding_type=SKELETAL_MESH`, `num_interpolation_points=100`,
`matching_section=0`, `target_binding_attribute=Name("None")`, and both requested/used
LOD fields are 0. `source_geometry_cache` and `target_geometry_cache` are null.

| GroomBindingAsset | Groom reference | `GroupInfos` (ren_root_count / ren_lod_count, sim_root_count / sim_lod_count) |
| --- | --- | --- |
| `GB_Hair_L_HighPonytail` | `Hair_L_HighPonytail` | (80,506 / 1, 1,207 / 1); (18,987 / 1, 371 / 1) |
| `GB_Hair_M_UpdoDutchBraid` | `Hair_M_UpdoDutchBraid` | (20,675 / 1, 200 / 1); (91,029 / 1, 887 / 1) |
| `GB_Hair_F_Ponytail_MessyWavy_01` | `G_Hair_F_Ponytail_MessyWavy_01` | (67,290 / 8, 715 / 8) |

The `ren_root_count` / `sim_root_count` values equal that groom's per-group
`num_curves` / `num_guides`. Note the observed `ren_lod_count` / `sim_lod_count`
difference: 1 for both groups of the first two bindings but 8 for the MessyWavy
binding, even though every groom exposes 8 LOD settings per group. The probe
does not reinterpret those counters.

### 1.5 ChaosOutfitAsset and ChaosClothAsset

| Asset (class) | `materials` count | `lod_info` count | skeleton property |
| --- | ---: | ---: | --- |
| `OA_ARCJ_SHORTS` (`ChaosOutfitAsset`) | 1 | 1 | not exposed on this class |
| `OA_Casual_M_Outfit` (`ChaosOutfitAsset`) | 16 | 4 | not exposed on this class |
| `vivi_tt101` (`ChaosOutfitAsset`) | 1 | 1 | not exposed on this class |
| `CA_ARCJ_SHORTS` (`ChaosClothAsset`) | 1 | 1 | `/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Common/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel` |
| `CA_Casual_M_Outfit` (`ChaosClothAsset`) | 16 | 4 | `/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/Common/SourceBodies/metahuman_base_skel.metahuman_base_skel` |
| `CA_tt101` (`ChaosClothAsset`) | 1 | 1 | `/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel` |

All six expose the same defaults for these fields: `min_lod.default=0`,
`min_quality_level_lod.default=0`, `disable_below_min_lod_stripping.default=False`,
`support_ray_tracing=True`, `ray_tracing_min_lod=0`,
`shadow_physics_asset=None`, `overlay_material=None`,
`overlay_material_max_draw_distance=0.0`, `asset_import_data=None`. The cloth
assets have `physics_asset=None`. `lod_info[i]` exposes `screen_size.default=1.0`
and `lod_hysteresis=0.0` for every LOD entry that exists.

Material slots: the two single-slot assets have `ARCJ_SHORTS` / `MI_tt101`; the
male outfit has 16 material entries repeating the slot names
`MI_M_Casual_Shirt`, `MI_M_Casual_Pant` and `MI_Casual_Slippers_Brown`. The
material entries expose their `material_interface` object (for example
`.../MaterialInstanceConstant'/Game/.../MI_M_Casual_Shirt.MI_M_Casual_Shirt'`).

**Dataflow wiring exposed by `dataflow_instance`** (`dataflow_asset` and
`dataflow_terminal` are readable; node counts are not — see section 1.7):

| Asset | `dataflow_asset` | terminal |
| --- | --- | --- |
| `OA_ARCJ_SHORTS` | `.../OA_ARCJ_SHORTS.OA_ARCJ_SHORTS:EmbeddedDataflow` | `OutfitAssetTerminal` |
| `OA_Casual_M_Outfit` | `.../Casual_M_Outfit/DF_Casual_M_Outfit.DF_Casual_M_Outfit` | `OutfitAssetTerminal` |
| `vivi_tt101` | `.../vivi_tt101.vivi_tt101:EmbeddedDataflow` | `OutfitAssetTerminal` |
| `CA_ARCJ_SHORTS` | `.../CA_ARCJ_SHORTS.CA_ARCJ_SHORTS:EmbeddedDataflow` | `ClothAssetTerminal` |
| `CA_Casual_M_Outfit` | `.../DF_Casual_M_Outfit.DF_Casual_M_Outfit` | `ClothAssetTerminal` |
| `CA_tt101` | `.../CA_tt101.CA_tt101:EmbeddedDataflow` | `ClothAssetTerminal` |

The table shortens paths with `...`; the JSON `observed.dataflow_instance.dataflow_asset.object_path`
and `observed.dataflow_instance.export_text` hold the full strings.

The `dataflow_instance.variable_overrides` **export text** (not a typed field)
for each outfit names its source cloth asset and source body part(s):

| Outfit | SourceAsset in text | SourceBodyParts in text |
| --- | --- | --- |
| `OA_ARCJ_SHORTS` | `/Game/Fab/MetaHuman_Casual_Shorts_01/ARCJ_SHORTS/CA_ARCJ_SHORTS.CA_ARCJ_SHORTS` | `/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody.NewMetaHumanCharacter_FullBody` |
| `OA_Casual_M_Outfit` | `/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/ClothAsset/CA_Casual_M_Outfit.CA_Casual_M_Outfit` | `/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/Common/SourceBodies/SK_Metahuman_Tall_Normal_Male.SK_Metahuman_Tall_Normal_Male` |
| `vivi_tt101` | `/Game/Fab/Top_-_101/vivi_tt101/CA_tt101.CA_tt101` | `/Game/Fab/Top_-_101/vivi_tt101/Core/SKM_preview.SKM_preview` |

The outfit piece count was **not readable as a property** (`pieces` is
C++-protected). Unreal's own load log reports it separately, during the normal
editor post-load build:

| Outfit | log evidence | pieces |
| --- | --- | ---: |
| `OA_ARCJ_SHORTS` | `LogChaosOutfitAsset: Display: [OA_ARCJ_SHORTS] Build start: InOutfit=ChaosOutfit_2 Pieces=1.` | 1 |
| `OA_Casual_M_Outfit` | `LogChaosOutfitAsset: Display: [OA_Casual_M_Outfit] Build start: InOutfit=ChaosOutfit_0 Pieces=1.` | 1 |
| `vivi_tt101` | `LogChaosOutfitAsset: Display: [vivi_tt101] Build start: InOutfit=ChaosOutfit_2 Pieces=1.` | 1 |

These are log-evidence counts from `UChaosOutfit`'s build, not values returned by
`get_editor_property`; the JSON keeps them under
`ue_log.outfit_build_events`. They are also not simulation mesh counts. The
male outfit's `lod_info_count=4` is not a piece count.

### 1.6 Unreal load warnings recorded in the probe run

The full raw lines are in `ue_log` in the JSON and in the probe log
`/tmp/mhpkg_groom_outfit_ue.log`. The relevant ones:

- `LogMetaHumanCharacterEditor: Warning: MetaHuman Optional Content folder not found. MetaHuman Creator plugin initialized with limited features.`
- Loading `/Game/Tina/MC_Tina` (optional character check in the same run) logs the
  two missing optional groom selections, identically to the earlier study:
  `WI_Eyebrows_M_Shaded` (Eyebrows) and `WI_Eyelashes_L_Curl` (Eyelashes) are
  missing from `InternalCollection`; Unreal removes those slot selections from
  `InternalCollection.DefaultInstance` in memory. No asset was saved.
- `LogSkeletalMesh: Error: Skeletal mesh of 12 bone influences requires unlimited
  bone influence mode. Influence truncation will occur and will not render
  correctly.` occurred 5 times while load built the outfit/binding skeletal
  dependencies. This is a Unreal load warning about those dependency meshes,
  not a groom count.
- 48 `LogSkeletalMesh: Display: [AssetLog] ... Fix LOD ... Material index ...`
  fixups were logged over the three dependency skeletal meshes
  (`NewMetaHumanCharacter_FullBody` 20, `SK_Metahuman_Tall_Normal_Male` 20,
  `SKM_preview` 8).
- The run used `-DDC-ForceMemoryCache` because the local Zen DDC service was not
  healthy/writable. That produces the environmental
  `LogDerivedDataCache: Error: Unable to use cache graph 'Installed' ... memory
  cache as a fallback` and several `LogZenServiceInstance` warnings; these are
  not asset-content findings. Without the flag the run stopped at a DDC fatal
  error before the probe executed.

`UnrealEditor-Cmd` returned exit status 1 and logged `Failure - 5 error(s), 8
warning(s)` after the probe printed `done`; the JSON was written after all 12
assets loaded (`asset_count_loaded: 12`). The editor's warning/error summary
block is excluded from the JSON's list of distinct probe warnings to avoid
duplicating lines.

### 1.7 What remains unavailable through this Python reflection API

These are limits observed on this UE 5.9 build. The script records the exact
exceptions under each asset's `access_errors`.

- **Per-LOD point/curve counts.** `HairGroupInfoWithVisibility.LODInfos` cannot
  be read (`Failed to find property 'lod_infos'`), and `export_text()` shows
  `LODInfos=` empty for all five groups. Only the LOD settings table (ratios,
  screen sizes, geometry types), not the resulting counts at each LOD, is
  available.
- **`HairGroupInfoWithVisibility.Flags`** is refused as protected
  (`is protected and cannot be read`). `export_text` prints `Flags=0` for all
  five groups, but it is text evidence, not a property read.
- **Card source-description field access is partial.**
  `material_slot_name` and `invert_uv` are not found under those Python names
  on `HairGroupsCardsSourceDescription` (and `material_slot_name` on
  `HairGroupsRendering`), although their values appear in `export_text`.
  `HairGroupCardsInfo` counts and `imported_mesh` are readable.
- **Outfit pieces, bodies and source outfit are protected.**
  `ChaosOutfitAsset.pieces`, `.bodies` and `.outfit` are refused
  (`Property '...' ... is protected and cannot be read`); `.outfit_collection`
  is not found. No Python accessor (`get_num_pieces`, etc.) exists. The same
  refusal occurs inside `unreal.LegacyPropertyAccess()`. Piece count is only
  available from the UE build log line quoted above; body count / body list,
  piece names, per-piece meshes and outfits' source model are not available
  this way. `DataflowInstance.Owner` is also protected.
- **Cloth simulation mesh count / collections are not exposed.** The C++
  `GetNumClothSimulationModels` / `GetCollections` accessors are not UFUNCTIONs
  (`hasattr` false for the names tested), and `UDataflow.nodes` is protected.
  Thus no simulation mesh / pattern / graph-node count is available from this
  Python API. What is readable is `lod_info_count` (1/4/1),
  `materials_count` (1/16/1), the skeleton and the dataflow asset/terminal.
- **No geometry buffers are read.** The probe does not expose strand positions,
  guide points, mesh vertex arrays, bone weights, cloth collections, or
  per-LOD post-decimation counts. It made no imports or renders; whether the
  strand data is fully present is not measured here.
- **Removed/renamed candidate properties.** `deformed_group_sections` and
  `effective_lod_bias` are not found on the GroomAsset in this 5.9 build;
  `GroomBindingAsset.bindings` is not found. These are recorded as `not_found`,
  not treated as observations. (`deformed_skeletal_mesh` exists only as a
  deprecated alias of `rigged_skeletal_mesh`; the probe reads the latter.)

## 2. Suggested Persona ingestion order (suggestions, not observations)

These are recommendations built from the observed fields above. They do not
add counts or claim any import has happened.

1. **Load the 12 packages by manifest class, not by filename.** Use the
   `GroomAsset` → `GroomBindingAsset` → `ChaosClothAsset` →
   `ChaosOutfitAsset` grouping. Treat a failed field read as unknown, and keep
   the per-asset `access_errors` alongside the imported data.
2. **Start with the GroomAsset group table.** Use `hair_groups_info[].num_curves`,
   `num_guides`, `num_curve_vertices`, `num_guide_vertices` and
   `max_curve_length` as the capacity/cardinality contract for the authoring
   strand & guide search. Pair it with the binding through the binding's `groom`
   reference, then with `group_infos[].ren_root_count` / `sim_root_count`.
   Read the actual strand/guide payload in a later, separate step; do not infer
   point buffers from these counts.
3. **Then build the LOD plan directly from the 8-entry table.** The observed
   ladder is LOD 0–1 `STRANDS`, LOD 2–4 `CARDS`, LOD 5–7 `MESHES`; honor
   `visible`, `curve_decimation`, `vertex_decimation`, `thickness_scale` and
   `global_interpolation` per group rather than flattening them. `lod_mode=DEFAULT`
   and `auto_lod_bias=0` in this payload.
4. **Import the card/mesh fallback only where the asset exposes it.** For
   HighPonytail and Updo, `hair_groups_cards[].imported_mesh` gives 10 StaticMesh
   card LODs per groom, with `cards_info` counts, atlas textures (2 of 3 slots)
   and `hair_groups_meshes[]` helmet LODs 5–7. For MessyWavy the card source
   description has 5 entries but null meshes and zero `cards_info` — mark its
   card fallback as unresolved rather than treating the zeroes as "no hair".
5. **Consume interpolation/binding settings next.** All groups use
   `guide_type=IMPORTED`, quality `HIGH`, `rigged_guide_num_curves=10`,
   `rigged_guide_num_points=4`; use the per-group density/distance values from
   the table. The bindings expose 100 interpolation points, matching section 0
   and the same head mesh as source/target. Flag the odd binding
   `ren_lod_count`/`sim_lod_count` (1 for two grooms, 8 for MessyWavy) for
   follow-up against the DCC authoring intent rather than silently normalizing it.
6. **Wire cloth/outfit by the dataflow override text.** The outfit's
   `dataflow_instance.variable_overrides` export text is the only place the
   source cloth asset and source body part linkage appears for this payload;
   pair each outfit with that cloth asset, then use the cloth `skeleton`,
   `materials` and `lod_info`. Use `lod_info_count` and `materials_count` as
   counts; do not use them as piece or simulation-mesh counts. Record the
   logged `Pieces=1` per outfit only as a cross-check from UE's build log.
7. **Keep the missing optional groom slots unresolved.** The character still
   references missing Eyebrows/Eyelashes groom items (`WI_Eyebrows_M_Shaded`,
   `WI_Eyelashes_L_Curl`); an importer must report them as unresolved and must
   not present the twelve loaded assets as a complete groom set.
8. **Gate any visual parity claim on an actual render.** No render was made
   here. Strands and meshes have not been imported or built by this probe.

## 3. Reproduction and files

Run with the UE 5.9 editor binary and the staged project (the exact command is
in the probe docstring):

```sh
MHPKG_GROOM_OUTFIT_MANIFEST=port_mounts/persona-mc-tina-inspection.json \
MHPKG_GROOM_OUTFIT_JSON=port_mounts/persona-mc-tina-groom-outfit.json \
MHPKG_GROOM_OUTFIT_TXT=port_mounts/persona-mc-tina-groom-outfit.txt \
MHPKG_GROOM_OUTFIT_LOG=/tmp/mhpkg_groom_outfit_ue.log \
MHPKG_GROOM_OUTFIT_INCLUDE_CHARACTER=1 \
/path/to/UnrealEditor-Cmd /tmp/mc_tina_ue/mc_tina.uproject \
  -run=pythonscript -Script="$PWD/scripts/ue_persona_mhpkg_groom_outfit_probe.py" \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -DDC-ForceMemoryCache > /tmp/mhpkg_groom_outfit_ue.log 2>&1

# After the engine process has exited, merge the tail of the stdout log
# (the missing-slot warnings and shutdown lines arrive after the script):
MHPKG_GROOM_OUTFIT_LOG=/tmp/mhpkg_groom_outfit_ue.log \
  python3 scripts/ue_persona_mhpkg_groom_outfit_probe.py --refresh-log
```

`MHPKG_GROOM_OUTFIT_ASSETS` overrides manifest discovery with comma/newline
separated package paths or object paths; `MHPKG_GROOM_OUTFIT_CLASS_FILTER`
selects a subset of the four classes. `--refresh-log` works in plain Python and
only re-reads the UE log into an existing JSON/TXT pair. The JSON is
`foreplay.persona.mhpkg-groom-outfit-probe.v1`; it contains the candidate
property errors, raw `export_text` evidence, per-asset `derived` counts,
top-level `summary`, the character check, and `ue_log`.
