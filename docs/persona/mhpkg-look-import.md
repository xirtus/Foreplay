# MetaHumanCharacter look-settings import

The editable `MetaHumanCharacter` asset in an `.mhpkg` is the authored look
payload: skin, eyes, makeup, head model, face evaluation, viewport and assembly
settings. This importer has two halves:

- [`scripts/ue_persona_mhpkg_probe.py`](../../scripts/ue_persona_mhpkg_probe.py)
  reads those properties from a loaded asset through Unreal Python's reflection
  API and writes a JSON report.
- [`crates/foreplay-persona/src/mhpkg_look.rs`](../../crates/foreplay-persona/src/mhpkg_look.rs)
  parses the report into typed, `serde`-based Rust structs and offers the small
  conversion to `SkinComplexionParams` that the authored data can support.

The real MC Tina report is written to the git-ignored
`port_mounts/persona-mc-tina-look.json`. The reference bytes stay in
`port_mounts/` and are not part of the distributable engine.

## Running the UE probe

The probe is parameterized by three environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MHPKG_LOOK_ASSET` | `/Game/Tina/MC_Tina` | Asset path passed to `unreal.EditorAssetLibrary.load_asset` |
| `MHPKG_LOOK_OUTPUT` | `<repo>/port_mounts/persona-mc-tina-look.json` | Output JSON path (parent directories are created) |
| `MHPKG_LOOK_EDITOR_LOG` | unset | Optional Unreal commandlet text log; when set, post-load "Removing slot selection with missing item" warnings become the explicitly `source: "editor_log"` evidence in `internal_collection.log_derived_missing_item_selections` |

Run it with the editor commandlet against a staged copy of the reference
project. The already-staged read-only project `/tmp/mc_tina_ue` can be reused:

```sh
MHPKG_LOOK_ASSET=/Game/Tina/MC_Tina \
MHPKG_LOOK_OUTPUT="$PWD/port_mounts/persona-mc-tina-look.json" \
MHPKG_LOOK_EDITOR_LOG=/tmp/persona_mhpkg_probe.log \
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
  /tmp/mc_tina_ue/mc_tina.uproject -run=pythonscript \
  -Script="$PWD/scripts/ue_persona_mhpkg_probe.py" \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  > /tmp/persona_mhpkg_probe.log 2>&1
```

If the command's stdout is redirected to a file, point `MHPKG_LOOK_EDITOR_LOG` at
that same file. It is read at the end of the probe, after UE has written its
post-load warnings.

On a machine where another editor is using the same staged cache, add
`-DDC-ForceMemoryCache -ddc=NoZenLocalFallback` as a separate project copy did
in this verification run. The probe itself only loads the asset and reads
properties; it never imports, builds, saves or modifies the reference asset.
It reports success with a `MHPKG_LOOK_OK ... output=...` line and writes the JSON
atomically (temporary file plus rename), with sorted keys and `allow_nan=False`.

### Reflection, not text scraping

1. `EditorAssetLibrary.load_asset(asset_path)` loads the authored character.
2. Top-level properties are read with `asset.get_editor_property(name)`.
3. Struct properties are read one at a time with `struct.get_editor_property`.
   The probe keys explicit field lists by the name from
   `struct.static_struct().get_name()`. The lists are in `STRUCT_FIELDS` in the
   script and mirror the Rust structs; deprecated skin duplicates and
   transient/internal fields are deliberately not emitted.
4. Enums use the reflected enumerator spelling (`Res4k`, `Iris006`, `Type2`,
   ...). UE Python exposes enum entry names as `UPPER_SNAKE`; the probe
   deterministically renders them back to the authored CamelCase spelling and
   keeps explicit tables for the few enums whose C++ names contain interior
   underscores (texture types), plus `LODn`/`UEFN` spelling. `TMap` keys use
   the same enum spelling and `TArray` becomes a JSON
   array. `TSoftObjectPtr`/soft paths become their asset path string, resolving
   to `null` when unset (for example `material_overrides.body` on MC Tina).
5. Failure to read a listed property raises and stops the probe; the script has
   no silent fallback and does not parse `repr` or `export_text` as a data
   format. The one `SoftObjectPath` helper uses the path string returned by
   `SoftObjectPath.export_text()` (the only path accessor UE exposes there).
   The only log use is the optional, explicitly labelled missing-selection
   evidence described below.

UE 5.9's Python reflection returns `FString`/`FName` values directly. The
`MetaHumanCharacterTextureInfo` value is a `MetaHumanCharacterTextureInfo`
struct with `size_x`, `size_y`, `num_slices`, `format`, `gamma_space`. These
five fields are read explicitly because its shorter `repr` omits them.

### InternalCollection, slots and missing-reference evidence

The probe also reads `asset.get_editor_property("internal_collection")` and its
default `MetaHumanInstance`. UE returns `Array` wrappers here, so the probe uses
`list()`, `len()` and iteration (the earlier attempts that printed the raw
`Array` repr yielded no rows). The calls used are:

- `collection.get_slot_names()`, `get_all_item_keys()`, `get_items()`,
  `get_item_keys_for_slot(slot)`, `get_item_slot_name(key)`,
  `get_item_display_name(key)`, `is_built()`, `get_quality()`,
  `get_pipeline()`, `get_pipeline_specification()`;
- `collection.get_default_instance()` then `get_slot_selections()`,
  `is_assembled()` and `get_allowed_item_keys_for_slot(slot)`;
- `collection.get_items()[i].get_editor_property(...)` for `slot_name`,
  `variation`, `display_name`, `wardrobe_item` and
  `wardrobe_item.principal_asset`;
- `key.get_principal_asset_or_external_wardrobe_item()` for an
  `EditorOnlyAssetReference`, converted with `is_null()`,
  `get_asset_name()` and `to_soft_object_path().export_text()`.

This produces these JSON members under `internal_collection`:

| Member | Meaning |
| --- | --- |
| `name`, `class`, `class_path`, `object_path` | Collection subobject identity (`InternalCollection`, `MetaHumanCollection`, ...:InternalCollection) |
| `is_built` | `collection.is_built()` |
| `quality` | Reflected build-quality enum (`Production` on MC Tina) |
| `pipeline`, `pipeline_specification` | `name`, `class`, `class_path`, `object_path` for the pipeline objects when present |
| `slot_names` | 11 virtual slot names in returned order |
| `all_item_keys` | 16 `PaletteItemKey` records in returned order: `variation`, `references_external_wardrobe_item`, `is_null`, `reference_path`, `reference_asset_name` |
| `items` | 16 `CollectionItem` records: `index`, `slot_name`, `variation`, `display_name`, `wardrobe_item`, `principal_asset` (`is_null`, `asset_name`, `path`), and `unresolved` (= `wardrobe_item` was null) |
| `available_item_keys_by_slot` | `get_item_keys_for_slot` result for every slot name, with the same key-record fields |
| `allowed_item_keys_by_slot` | `instance.get_allowed_item_keys_for_slot` result for every slot name |
| `default_instance` | instance identity, `is_assembled`, `slot_selections` (`slot_name`, `selected_item`, `resolved_slot_name`, `resolved_display_name`) and `unselected_slot_names` |
| `log_derived_missing_item_selections` | Optional, explicitly `source: "editor_log"` warnings; never mixed into live selections |

**Null-key lookup caveat.** On this asset nine `all_item_keys` entries have a
null principal reference (`is_null: true`, no reference path). UE's
`get_item_slot_name`/`get_item_display_name` lookup on such a null key returns
an arbitrary hash-bucket hit (observed: every one reported `Eyelashes` /
`Eyelashes_L_SlightCurl_Binding`). The probe therefore only calls those
lookups for non-null keys and writes `resolved_slot_name` /
`resolved_display_name` as `null` for null keys. The reliable slot/display data
for those chips comes from `get_items()[i]` (`slot_name`, `display_name`,
`wardrobe_item: null`).

**Direct head/body/face references.** `MetaHumanCharacter` exposes no Python
`head`, `body` or `face` object properties in UE 5.9. The probe attempts all
three with `get_editor_property` and writes `direct_object_references` with
`head`/`body`/`face: null` plus the verbatim failure strings in
`lookup_errors` (for example `MetaHumanCharacter: Failed to find property
'head' ...`). There is therefore no standalone head/body/face mesh reference to
report. The only live object references are the collection item
`wardrobe_item` and `principal_asset` paths described above; valid ones point
to `MC_Tina` (Character), the outfit assets and the Peachfuzz groom assets.

**Log-derived missing selections.** UE's `MetaHumanInstance::PostLoad` removes
slot selections whose item is missing from the collection *before* Python can
inspect the instance. `instance.get_slot_selections()` consequently returns
only the four valid selections below. To preserve the lost evidence, setting
`MHPKG_LOOK_EDITOR_LOG` makes the probe copy the exact
`LogMetaHumanCharacterPalette: Warning: Removing slot selection with missing
item from Instance ...` lines into
`internal_collection.log_derived_missing_item_selections`. Each record has
`source: "editor_log"`, `item_name`, `asset_path`, `variation`,
`instance_path`, `collection_path` and the verbatim `message`. These records are
explicitly log-derived, not reflection observations and not live selections.

## JSON schema (`foreplay.mhpkg-look/1`)

Top-level keys:

| Key | Contents |
| --- | --- |
| `schema` | Always `foreplay.mhpkg-look/1` |
| `asset` | `name`, `class`, `class_path`, `object_path`, `loaded_asset_path`, `engine_version` |
| `preview_material_type` | Reflected `MetaHumanCharacterSkinPreviewMaterial` label |
| `fixed_body_type` | bool |
| `has_high_resolution_textures` | bool |
| `skin_settings` | `skin`, `freckles`, `accents`, `desired_texture_sources_resolutions`, `texture_material_overrides` |
| `eyes_settings` | `eye_left`, `eye_right`; each has `iris`, `pupil`, `cornea`, `sclera` |
| `makeup_settings` | `foundation`, `eyes`, `blush`, `lips` |
| `head_model_settings` | `eyelashes`, `teeth` |
| `face_evaluation_settings` | `global_delta`, `high_frequency_delta`, `head_scale` |
| `viewport_settings` | environment, background, light rotation, LOD, camera, quality profile and overlay flags (including `face_bone_size` and `body_bone_size`) |
| `assembly_settings` | pipeline type/quality, directories, names, `bake_makeup`, `export_zip_file` |
| `high_res_body_textures_info` | object keyed by `EBodyTextureType` label; values are texture-info structs |
| `synthesized_face_textures_info` | object keyed by `EFaceTextureType` label; values are texture-info structs |
| `body_textures`, `synthesized_face_textures` | transient texture maps (empty in the authored on-disk payload) |
| `internal_collection` | Optional (serde-default) identity/slot data: `is_built`, `quality`, pipeline objects, `slot_names`, `all_item_keys`, `items`, `available_item_keys_by_slot`, `allowed_item_keys_by_slot`, `default_instance` selections, and explicitly log-derived missing-selection evidence |
| `direct_object_references` | Optional (serde-default) `head`/`body`/`face` direct object lookups plus `lookup_errors`; all three are null on UE 5.9 |

Skin and related details:

- `skin_settings.skin`: `u`, `v`, `show_top_underwear`, `body_texture_index`,
  `face_texture_index`, `roughness`, the three palm values, nail colours and
  nail intensity/metallic/roughness values.
- `skin_settings.freckles`: `density`, `strength`, `saturation`, `tone_shift`,
  `mask`.
- `skin_settings.accents`: `scalp`, `forehead`, `nose`, `under_eye`, `cheeks`,
  `lips`, `chin`, `ears`; each has `redness`, `saturation`, `lightness`.
- `skin_settings.desired_texture_sources_resolutions`: `face_albedo`,
  `face_normal`, `face_cavity`, `face_animated_maps`, `body_albedo`,
  `body_normal`, `body_cavity`, `body_masks`.
- `skin_settings.texture_material_overrides`: `enable_texture_overrides`,
  `texture_overrides` (`face` and `body` maps from texture-slot label to asset
  path), `enable_material_overrides`, `material_overrides` (`skin`,
  `teeth_and_eyes`, `body`), `inherit_ui_params_and_src_textures`.
  A soft-object map entry can be present while its path is unset: UE Python
  reflection returns `null` for that value. The importer keeps such an entry
  as `Option<String>::None` in the map (it is not dropped or replaced by an
  empty path). Halloween and skotukeda's `texture_overrides.face` have two
  such entries; see
  [metahuman-look-extraction.md](metahuman-look-extraction.md).

Eye details: iris `pattern`, `rotation`, primary/secondary colour U/V,
`color_blend`, colour blend softness, blend method, shadow details, limbal-ring
size/softness/colour, global saturation and tint; pupil dilation/feather; cornea
size, limbus softness/colour; sclera rotation, custom-tint flag/tint,
transmission spread/colour, vascularity intensity/coverage. Both eyes are
captured independently.

Makeup details: foundation (`apply_foundation`, `preset_index`, colour,
intensity, roughness, concealer); eye makeup (type, colours, roughness, opacity,
metalness); blush (type, colour, intensity, roughness); lips (type, colour,
roughness, opacity, metalness). The Rust field for the JSON `type` key is
`r#type`.

Head model details: eyelash type, dye colour, melanin, redness, roughness,
salt-and-pepper, lightness, `enable_grooms`; all twelve teeth shaping values
plus teeth/gum/plaque colours and plaque amount.

### MC Tina observation (UE 5.9)

The ignored report for `/Game/Tina/MC_Tina` records `asset.name == "MC_Tina"`
and `asset.class == "MetaHumanCharacter"` with `preview_material_type ==
"Editable"`, `fixed_body_type == false` and
`has_high_resolution_textures == true`. Its substantive values are:

- skin roughness `1.0`, palm lightness/tint/cavity darkness `0.75` / `0.5` /
  `0.15`; freckles `(density 0.12, strength 0.2, saturation 0.6, tone shift
  0.65, mask Type2)`; accent redness on nose/under-eye/cheeks `0.85` / `0.763`
  / `0.801` (all other accents `0.5`); every desired texture source `Res4k`.
- texture overrides: face `Basecolor` → `/Game/Tina/Tex/head/Head.Head`,
  face `Normal` → `/Game/Tina/Tex/head/2.2`; body `Body_Basecolor` →
  `/Game/Tina/Tex/Body/Body.Body`, `Chest_Normal` → `/Game/Tina/Tex/Body/2.2`,
  `Body_Underwear_Mask` → `/Engine/EngineResources/Black.Black`. Texture
  overrides are enabled; material overrides are disabled.
- 11 `high_res_body_textures_info` entries and 9
  `synthesized_face_textures_info` entries (4096×4096, one slice each); both
  transient maps are empty.
- both eyes use `Iris006`, blend `0.837016`, limbal-ring size `0.775` and
  softness `0.085849`, global saturation `4.0`, pupil dilation `0.955` with
  feather `0.66`, cornea size `0.185` and limbus softness `0.0905`, custom
  sclera tint `(0.878125, 0.837268, 0.816840)`, transmission spread `0.03`,
  vascularity intensity `0.0` with coverage `0.1`.
- makeup: foundation applied (intensity/roughness/concealer all `0.1`), eye
  type `ThinLiner` (roughness `0.75`, opacity `0.85`), blush and lips `None`.
- head model: eyelashes `LongCurl` with grooms enabled (melanin `0.3`, redness
  `0.28`, roughness `0.25`, salt-and-pepper `0.2`); dental shaping values are
  zero and teeth/gum/plaque colours are white.
- face evaluation `global_delta 1.0`, `high_frequency_delta 0.0`,
  `head_scale 1.0`; viewport `Studio`, light rotation `-43.043468`, `LOD0`,
  camera frame `Face`; assembly `Cinematic` / `High`, root
  `/Game/MetaHumans`, common `/Game/MetaHumans/Common`, `AnimBP`,
  `name_override "MC_Tina"`, `bake_makeup true`.

### InternalCollection observation (UE 5.9)

The generated MC Tina JSON records the following live observations.

- Collection: `InternalCollection`, class `MetaHumanCollection`, path
  `/Game/Tina/MC_Tina.MC_Tina:InternalCollection`; `is_built == false`,
  `quality == "Production"`. Pipeline `BP_DefaultPipeline_C_934` (class
  `BP_DefaultPipeline_C`, class path
  `/MetaHumanCharacter/BuildPipeline/BP_DefaultPipeline.BP_DefaultPipeline_C`,
  object path
  `/Game/Tina/MC_Tina.MC_Tina:InternalCollection.BP_DefaultPipeline_C_934`)
  with specification object `Specification`
  (`MetaHumanCharacterPipelineSpecification`, object path
  `/Game/Tina/MC_Tina.MC_Tina:InternalCollection.BP_DefaultPipeline_C_934.Specification`).
- Slot names (11, in order): `Hair`, `Eyebrows`, `Beard`, `Mustache`,
  `Eyelashes`, `Peachfuzz`, `Outfits`, `Top Garment`, `Bottom Garment`,
  `SkeletalMesh`, `Character`.
- `get_items()` has 16 entries. 9 have `wardrobe_item: null` and are marked
  `unresolved: true`: item 1 `Eyelashes` / `Eyelashes_L_SlightCurl_Binding`;
  2 `Eyebrows` / `Eyebrows_M_Shaded_Binding`; 3-5 and 7-9 six `Hair`
  bindings (`Hair_S_Pixie_Binding`, `Hair_S_LowPonytail_Binding`,
  `Hair_S_BobLayered_Binding`, `Hair_M_SideSweptFringe_Binding`,
  `Hair_M_BobStraight_Binding`, `Hair_S_UpdoBraids_Binding`); 6 `Eyelashes` /
  `Eyelashes_L_Curl_Binding`. The other 7 resolve: 0 `Character` / `MC_Tina`,
  10-12 three `Outfits` entries (`vivi_tt101`, `OA_ARCJ_SHORTS`,
  `OA_Casual_M_Outfit`), and 13-15 three `Peachfuzz` entries
  (`GB_Hair_M_UpdoDutchBraid`, `GB_Hair_L_HighPonytail`,
  `GB_Hair_F_Ponytail_MessyWavy_01`).
- `all_item_keys` has 16 entries, 9 of them null (`is_null: true`, no path,
  `variation: "None"`, `references_external_wardrobe_item: false`). The first
  key resolves to `MC_Tina` at `/Game/Tina/MC_Tina.MC_Tina`. The valid
  external keys carry their `/Game/Fab/.../WI_*.WI_*` paths.
- Available keys per slot (including null keys): `Hair` 6, `Eyebrows` 1,
  `Eyelashes` 2, `Peachfuzz` 3, `Outfits` 3, `Character` 1; `Beard`,
  `Mustache`, `Top Garment`, `Bottom Garment`, `SkeletalMesh` are 0.
  `allowed_item_keys_by_slot` returned 0 keys for all 11 slots in this probe
  session (reported verbatim; collection `is_built` is false).
- Default instance: `DefaultInstance`, class `MetaHumanInstance`, path
  `/Game/Tina/MC_Tina.MC_Tina:InternalCollection.DefaultInstance`,
  `is_assembled == false`. After UE's post-load cleanup, `get_slot_selections()`
  has exactly 4 entries in this order: `Outfits` -> `vivi_tt101` (key path
  `/Game/Fab/Top_-_101/WI_vivi_tt101.WI_vivi_tt101`), `Peachfuzz` ->
  `GB_Hair_F_Ponytail_MessyWavy_01`, `Outfits` -> `OA_ARCJ_SHORTS`, `Character`
  -> `MC_Tina`. `unselected_slot_names` after load: `Hair`, `Eyebrows`,
  `Beard`, `Mustache`, `Eyelashes`, `Top Garment`, `Bottom Garment`,
  `SkeletalMesh`.
- Log-derived (not live reflection): UE's post-load warnings removed two
  selections before Python observed the instance - `WI_Eyebrows_M_Shaded` at
  `/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded`
  and `WI_Eyelashes_L_Curl` at
  `/MetaHumanCharacter/Optional/Grooms/Bindings/Eyelashes/WI_Eyelashes_L_Curl.WI_Eyelashes_L_Curl`.
  Both have `variation: "None"`, `source: "editor_log"`, instance
  `/Game/Tina/MC_Tina.MC_Tina:InternalCollection.DefaultInstance`, and
  collection `/Game/Tina/MC_Tina.MC_Tina:InternalCollection`. A live
  `EditorAssetLibrary.does_asset_exist` check on those two package paths
  returned `false` in the exploration run; the JSON records the warning
  evidence, not a resolved selection.
- Direct `head` / `body` / `face` property lookups all failed with
  `MetaHumanCharacter: Failed to find property ...` and are stored as null plus
  `lookup_errors`; no such direct object references are exposed. There is no
  captured head/body/face mesh object beyond the collection's item records
  (the 7 resolved item principal assets are `MC_Tina`, the three outfit assets
  and three groom assets; the 9 unresolved items have no principal asset).

## Rust API

```rust
use foreplay_persona::mhpkg_look::{MhpkgLookSpec, MhpkgLookError};

fn load(json: &str) -> Result<foreplay_persona::runtime_look::RuntimeLookDocument, MhpkgLookError> {
    let spec: MhpkgLookSpec = MhpkgLookSpec::from_json_str(json)?;
    Ok(spec.to_runtime_look())
}
```

The typed runtime look document (`runtime_look::RuntimeLookDocument`, round
37) is the G4-1 production path: layers/value types/masks/texture roles plus
a lossless active-field report. The older
`to_skin_complexion_params() -> SkinComplexionParams` helper is kept for
compatibility only and is not called by `to_runtime_look()`. See
[research/g4-1-runtime-look.md](research/g4-1-runtime-look.md).

`MhpkgLookSpec::from_json_str(&str) -> Result<MhpkgLookSpec, MhpkgLookError>`:

- Validates the `foreplay.mhpkg-look/1` schema tag; a different tag is
  `MhpkgLookError::UnsupportedSchema { found, expected }`.
- Uses required serde fields for every top-level section and every nested
  struct field, so a truncated report is `MhpkgLookError::Json` (serde's
  missing-field error) rather than silently defaulted zeros.
- Enum labels stay `String` on purpose: UE may add enumerators and the importer
  must still preserve the authored label rather than fail or guess a default.
- `high_res_body_textures_info` / `synthesized_face_textures_info` are
  `BTreeMap<String, TextureInfo>`; the transient texture maps are
  `BTreeMap<String, String>` and default to empty when absent.
- `internal_collection: Option<InternalCollectionSpec>` and
  `direct_object_references: Option<DirectObjectReferences>` are
  `#[serde(default)]`. JSON written before collection support was added still
  parses with both fields `None`; the previous fixture is retained as the
  legacy-shape test.
- `InternalCollectionSpec` exposes typed `PaletteItemKey`, `CollectionItem`,
  `AssetReference`, `SlotSelection`, `DefaultInstanceReport`,
  `LogDerivedMissingItemSelection` and `LookObjectIdentity` records. Its list
  and map fields are also serde-defaulted. `AssetReference.is_null` and
  `PaletteItemKey.is_null` are explicit so unresolved references are never
  mistaken for empty strings; `CollectionItem.unresolved` records a null
  `wardrobe_item`.
- The type derives `Debug`, `Clone`, `PartialEq`, `Serialize` and `Deserialize`,
  so JSON round-trips are lossless for the captured fields. Unknown extra JSON
  fields are ignored for forward compatibility.

The module is `#![forbid(unsafe_code)]` and needs no new dependency.

## Legacy compatibility shortcut: conversion to `SkinComplexionParams`

**This shortcut is compatibility-only; the G4-1 production path is `to_runtime_look()` / `RuntimeLookDocument` above.**

`SkinComplexionParams` (in `skin_optics.rs`) actually contains these fields:
`melanin`, `hemoglobin_flush`, `scatter_radius_mm`, `pore_scale`,
`oil_sheen`, `sweat_amount`, `freckle_density`, `ior` and
`separable_sss_weights: [Vec3; 6]`.

`to_skin_complexion_params()` maps only what has an exact counterpart:

| Authored value | Persona field | Treatment |
| --- | --- | --- |
| `skin_settings.freckles.density` | `freckle_density` | Exact mapping; clamped to the field's documented `[0, 1]` range |

Everything else is left at `SkinComplexionParams::default()`, deliberately:

| Authored value(s) | Why it is not mapped |
| --- | --- |
| `skin.roughness` | A PBR roughness multiplier, not `oil_sheen` (sebum) and not `pore_scale` (micro-pore detail scale); deriving either would invent a value. |
| `accents.*.redness/saturation/lightness` | Eight per-region masks have no region fields in `SkinComplexionParams`. Collapsing them into global `hemoglobin_flush` would erase the authored spatial variation. |
| `palm_lightness`, `palm_tint`, `palm_cavity_darkness`, nail colour/intensity/metallic/roughness | No hand/foot or nail inputs exist in `SkinComplexionParams`. |
| `freckles.strength`, `saturation`, `tone_shift`, `mask` | No counterparts; only density is exposed. |
| `melanin`, `hemoglobin_flush`, `scatter_radius_mm`, `oil_sheen`, `sweat_amount`, `ior`, `separable_sss_weights` | The character payload does not author these scalars; skin colour comes from the texture sets and redness from accents. Defaults are preserved rather than made up. |
| Eyes, makeup, teeth, face evaluation, viewport, assembly | They are retained typed on `MhpkgLookSpec` but are outside `SkinComplexionParams`'s scope. |

This is an intentional approximation boundary, not a claim that MC Tina's
appearance is fully represented by `SkinComplexionParams`: a fuller Persona
skin material should consume the typed spec (dimensions, overrides, freckles,
accents and palette inputs) alongside the texture pipeline.

## Verification

```sh
cargo test --locked -q -p foreplay-persona --lib mhpkg_look
```

The test module contains a self-contained fixture that exercises every
required section, round-trip serialization, missing-section and schema checks,
the complexion mapping, and (in
`collection_and_slot_data_are_typed_when_present`) optional collection data and
explicit log-derived entries. `real_mc_tina_probe_parses_when_present` reads the
ignored `port_mounts/persona-mc-tina-look.json` when it exists and verifies the
observed MC Tina values, all 16 items/keys, the null-key count, slot availability,
the four post-load selections, the two log-derived missing selections and the
unavailable direct `head`/`body`/`face` lookups; on a clean checkout where that
ignored file is absent it prints a skip notice and returns successfully.
