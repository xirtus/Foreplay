# MetaHuman `.mhpkg` class-backed character plan

`foreplay_persona::mhpkg_plan` converts an `MhpkgInspection` (the per-UAsset
class records from `inspect_mhpkg`) into deterministic import units. It never
opens the archive: callers use `MhpkgCharacterPlan::from_inspection(&inspection)`
or the `From<&MhpkgInspection>` impl. The example `inspect_mhpkg_plan` accepts
either a package or a saved `inspect_mhpkg --json` inspection.

```sh
cargo run --locked -p foreplay-persona --example inspect_mhpkg_plan -- \
  port_mounts/persona-mc-tina-inspection.json
cargo run --locked -p foreplay-persona --example inspect_mhpkg_plan -- \
  port_mounts/persona-mc-tina-inspection.json --json
```

## API

`MhpkgCharacterPlan` exposes:

- `uasset_count`, `class_count`, `class_counts` (root-export class totals from
  `inspection.uassets`, checked against `inspection.class_counts` with a
  warning on mismatch);
- `root_packages`: the `MetaHumanCharacter`-class UAsset records;
- `dna_assets`, plus `face_dna` / `body_dna`: `DNA`-class records with a
  `MhpkgDnaAssetPlan { role, asset, stream: Option<MhpkgDnaStreamPlan> }`.
  `stream` carries `offset` (relative to its UAsset), `byte_len`, `version`
  and `layer_count`, cloned from `inspection.dna_streams`;
- `grooms: Vec<MhpkgGroomBundle>`: `groom_assets`, `groom_binding_assets`,
  `skeletons`, `skeletal_meshes`, `physics_assets`, `materials`,
  `material_instances`, `material_functions`, `textures`, `static_meshes`,
  `dataflows`, `other_assets`, `warnings`;
- `outfits: Vec<MhpkgOutfitBundle>`: `chaos_outfit_assets`,
  `chaos_cloth_assets`, `dataflows`, `skeletal_meshes`, `static_meshes`,
  `skeletons`, `physics_assets`, `materials`, `material_instances`,
  `material_functions`, `textures`, `texture_arrays`, `other_assets`,
  `warnings`;
- `fab_groups: Vec<MhpkgFabGroup>`: for every top-level `Fab/` directory its
  `name`, `path`, class-backed `kind` (`groom`, `outfit`, `groom_and_outfit`,
  `other`), `asset_count`, `total_bytes`, `class_counts`;
- `assets_outside_fab_groups`, `textures: Vec<MhpkgTexturePlan>`,
  `texture_role_counts` (`skin`, `groom`, `outfit`, `placeholder`, `unknown`,
  `total`) and plan-level `warnings`;
- helper counts: `groom_bundle_count()`, `outfit_bundle_count()`,
  `dna_asset_count()`, `fab_group_count()`, `texture_role_count(role)`.

Every asset vector is sorted by path. `MhpkgTexturePlan` keeps its
`MhpkgUAssetRecord`, `role`, `fab_group` and the winning path/group rule as
`reason`.

```rust
let inspection: MhpkgInspection = serde_json::from_str(&json)?;
let plan = MhpkgCharacterPlan::from_inspection(&inspection);
assert_eq!(plan.grooms.len(), 3);
let face = plan.face_dna.as_ref().unwrap();
let stream = face.stream.as_ref().unwrap();
assert_eq!((stream.offset, stream.byte_len), (2_136, 11_046_526));
```

## Collection identity resolution (not the bundle heuristic)

`MhpkgCharacterPlan::resolve_identity(&MhpkgLookSpec) -> Result<MhpkgIdentityResolution, MhpkgIdentityError>`
reads only `look.internal_collection`; it never uses the Fab-directory bundle
grouping to choose an identity. `MhpkgIdentityError` has
`MissingInternalCollection` and `MissingDefaultInstance` variants.

`MhpkgIdentityResolution` exposes:

- `live_selections`: live `default_instance.slot_selections`, in order;
- `log_derived_missing`: entries from
  `log_derived_missing_item_selections`, never treated as live selections;
- `unselected_slot_names`, `slot_names`, `collection_item_count`,
  `resolved_collection_item_count` and `unresolved_collection_items`;
- `collection_object_path`, `default_instance_object_path`,
  `direct_object_references` (copied from the look spec) and `warnings`;
- helpers `live_selection_count()`, `resolved_live_selection_count()`,
  `log_derived_missing_count()`, `unresolved()`, `resolved_outfits()`,
  `resolved_grooms()` and `resolved_character()`.

Each `MhpkgIdentitySelection` has `source: MhpkgIdentitySource`
(`LiveSlotSelection` or `EditorLogMissingSelection`), `slot_name`,
`slot_name_inferred`, `item_name`, `variation`, `collection_item_index`, the
raw `look_object_path` and normalized `package_path`, the matched `asset`, the
linked collection item's `principal_look_object_path`,
`principal_package_path` and `principal_asset`, `category`
(`Character`/`Outfit`/`Groom`/`Other`), `bundle`, `resolved` and `warnings`.
`MhpkgIdentityAssetMatch` records the plan path, normalized UE package path,
package class and bytes; `MhpkgIdentityBundle` records the matching
`MhpkgFabGroupKind` plus `fab_group`/`fab_group_path`.

Look object paths are normalized by stripping the `.ObjectName` suffix and
subobject (`:...`) suffixes, then matched against the plan records retained in
its root, DNA, groom/outfit bundle and texture buckets. Ambiguous matches are
refused with a warning. A live selection is `resolved` only when its chosen
item path and the linked collection item's principal asset both match plan
records and the collection item is not marked `unresolved`; a log-derived
missing entry always stays `resolved == false` and carries
`source == EditorLogMissingSelection`. The real MC Tina look gives 4 live
selections (`Outfits` vivi_tt101, `Peachfuzz`
GB_Hair_F_Ponytail_MessyWavy_01, `Outfits` OA_ARCJ_SHORTS, `Character`
MC_Tina), 2 log-derived missing entries (`WI_Eyebrows_M_Shaded`,
`WI_Eyelashes_L_Curl`), 16 collection items (7 resolved / 9 unresolved), 11
slots and 8 unselected slots. The direct head/body/face object lookups are
`None` and their three lookup errors are retained as a warning.

## Grouping rules

1. A top-level Fab group is the prefix ending at
   `<...>/Fab/<directory>/` (the first `Fab` path component).
2. A group is a **groom** bundle when it contains a `GroomAsset`, an **outfit**
   bundle when it contains a `ChaosOutfitAsset` or `ChaosClothAsset`. Both
   kinds emit both bundles and a warning. A group with neither emits no
   bundle (and a warning). This is class-backed; the directory only decides
   which assets travel together.
3. Bundle sub-fields are filled by exact `MhpkgUAssetRecord::package_class`;
   anything without a dedicated field is kept in `other_assets`.
4. A `DNA` asset's role comes from the filename (`face`/`body`) first, then
   from a `Face`/`Body` directory component. Ambiguous/missing markers become
   `unknown` and produce a warning. If an asset has more than one validated
   stream, the first by offset is recorded (warning) - the complete layer
   table stays in `inspection.dna_streams`.
5. `Texture2D` roles use this order: placeholder (`/Placeholders/` or
   `T_Flat_*`), then skin (root `Tex/`, `/Lookdev_UHM/`, `/Body/Baked/`,
   `/Common/Optional/BodyTextures/`, `/MetaHumans/Common/Textures/`, or a
   `T_Body_*`/`T_Skin*`/`_skinMicro*` filename), then the class-backed Fab
   group kind (groom, then outfit), otherwise unknown. Path rules win over
   group kind, so shared character skin textures inside an outfit group stay
   skin.

## MC Tina inspection result

`port_mounts/persona-mc-tina-inspection.json` resolves to 280 UAssets across
22 classes, one root `MC_Tina.uasset` (`MetaHumanCharacter`), and six Fab
groups (5 assets sit outside them: the root and four `Tex/` textures).

| Fab group | Kind | Assets |
| --- | --- | ---: |
| `MetaHuman_Casual_Shorts_01` | outfit | 110 |
| `MetaHuman_Long_High_Ponytail_Groom` | groom | 44 |
| `MetaHuman_Updo_Dutch_Braid_Groom_00` | groom | 43 |
| `MetaOutfits_-_Casual_Wear_-_Male_Outfit` | outfit | 30 |
| `Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00` | groom | 23 |
| `Top_-_101` | outfit | 25 |

It produces 3 groom bundles and 3 outfit bundles. Each groom bundle has one
`GroomAsset`, one `GroomBindingAsset`, one `Skeleton`, one `SkeletalMesh` and
one `PhysicsAsset` (plus its materials, textures, static meshes and Dataflow
where present). Each outfit bundle has one `ChaosOutfitAsset` and one
`ChaosClothAsset`; the shorts group also owns face/body outfit meshes, the two
DNA assets and the shared character textures.

The two DNA assets are:

| Role | Asset suffix | Stream offset | Stream bytes |
| --- | --- | ---: | ---: |
| face | `MetaHumans/Common/Face/SKM_Face_DNA.uasset` | 2,136 | 11,046,526 |
| body | `MetaHumans/Alina/Body/SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset` | 2,238 | 4,563,067 |

Both streams are version 2.8 with 11 layers. The 97 classified `Texture2D`
packages are skin 33, groom 22, outfit 32, placeholder 10 and unknown 0.

Expected warnings for this inspection: the global Fab-directory heuristic
note; the shorts outfit group has no Dataflow package; `Top_-_101` has no
Dataflow package; and the shorts outfit group contains the two character DNA
packages (they stay in its `other_assets` as well as being resolved in
`dna_assets`).

## Limitations

- Fab-directory bundle membership is a deterministic heuristic, not proof of
  dependency ownership. Packages referenced from another directory, or items
  whose packages live outside their Fab group, are not pulled in. Missing
  optional references (for example the two grooms absent from the MC Tina
  archive) are not discovered here.
- Only a group's class presence selects it as groom/outfit. When a group has
  several assets of one role, the bundle keeps all of them and reports that
  pairing is unresolved; it does not pair individual assets by reference.
- DNA role selection is a filename/path heuristic. It does not resolve
  `InternalCollection` slots or explicit texture overrides from the
  `MetaHumanCharacter` payload. If several assets fit a role, the first by
  path is exposed as `face_dna`/`body_dna`, with a warning.
- Texture roles cannot be proven from the UAsset header; they use the path
  patterns above and the Fab group kind. `unknown` is honest, not an error.
- The plan validates only the inspection's class records and DNA stream
  summaries. It does not re-read UAsset bytes or decode geometry, materials or
  groom/cloth content.
