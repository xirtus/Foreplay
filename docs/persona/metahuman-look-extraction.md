# MetaHuman example look extraction (UE 5.9, round 3)

**Snapshot:** 2026-12-20. The three other local Fab `.mhpkg` examples now have
an authored-look JSON extracted from their editable `MetaHumanCharacter` asset
with the Unreal Editor 5.9 Python reflection probe. MC Tina's original
extraction and the JSON schema are in
[mhpkg-look-import.md](mhpkg-look-import.md); the whole suite is in
[metahuman-example-suite.md](metahuman-example-suite.md).

The look JSON, inspect JSON and gzipped UE logs are local reference evidence
under the git-ignored `port_mounts/` (or ephemeral `/tmp`). Reference packages
were read only and no release assets were written.

## Result

| Package | UE asset object path | Look JSON | Slots | Collection items | Resolved items | Live selections | Log-derived missing |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `halloween.mhpkg` | `/Game/Characters/Halloween.Halloween` | [persona-halloween-look.json](../../port_mounts/persona-halloween-look.json) | 11 | 51 | 1 | 1 | 3 |
| `mhc_nr.mhpkg` | `/Game/MyMetahumans/NR/MHC_NR.MHC_NR` | [persona-mhc-nr-look.json](../../port_mounts/persona-mhc-nr-look.json) | 11 | 29 | 1 | 1 | 5 |
| `skotukeda6.mhpkg` | `/Game/Characters/skotukeda.skotukeda` | [persona-skotukeda-look.json](../../port_mounts/persona-skotukeda-look.json) | 11 | 48 | 1 | 1 | 6 |

"Resolved items" are collection items with a non-null `wardrobe_item`
(`unresolved == false`). "Live selections" are `get_slot_selections()` after
UE's post-load missing-reference cleanup. "Log-derived missing" records are
explicit `source: editor_log` evidence and are never live selections.

All three looks report `asset.class == "MetaHumanCharacter"`,
`preview_material_type == "Editable"`, `fixed_body_type == false`,
`has_high_resolution_textures == true`,
`internal_collection.is_built == false`, `quality == "Production"`, 11 high-res
body texture-info entries, 9 synthesized face texture-info entries, and an
empty `allowed_item_keys_by_slot` for every slot. Every package lists the same
11 slot names, in order: `Hair`, `Eyebrows`, `Beard`, `Mustache`, `Eyelashes`,
`Peachfuzz`, `Outfits`, `Top Garment`, `Bottom Garment`, `SkeletalMesh`,
`Character`.

## Identity resolution (`inspect --look --json`)

| Package | Live slot selection | Display name | Selected / principal package | Resolved | Unresolved items by slot |
| --- | --- | --- | --- | --- | --- |
| `halloween.mhpkg` | `Character` | `test` | `/Game/Characters/Halloween` | true | Hair 21, Eyebrows 18, Eyelashes 5, Beard 2, Mustache 2, Peachfuzz 1, Outfits 1 |
| `mhc_nr.mhpkg` | `Character` | `MHC_CH_clo` | `/Game/MyMetahumans/NR/MHC_NR` | true | Beard 9, Hair 8, Mustache 6, Eyebrows 4, Eyelashes 1 |
| `skotukeda6.mhpkg` | `Character` | `test` | `/Game/Characters/skotukeda` | true | Hair 19, Eyebrows 14, Beard 6, Mustache 4, Eyelashes 2, Peachfuzz 1, Outfits 1 |

Each package has exactly **one** live selection (`Character`, variation
`None`, its own character asset); `resolved == true`, category `character`,
`collection_item_index == 0`, and the other ten slots are in
`unselected_slot_names`. Every other collection item has a null
`wardrobe_item` (50 / 28 / 47 unresolved) and is never promoted to a selected
identity. The palette `available_item_keys_by_slot` lists candidate labels
(for example Halloween Hair 21, Eyebrows 18, Eyelashes 5) but they have no
resolvable principal asset in these packages.

After a look is attached, each package adds the same two identity warnings:
direct head/body/face object references are unavailable (three lookup errors
retained), and `collection items: 1 resolved, N unresolved`. The three plan
warnings (Fab-directory heuristic, no face DNA asset, no body DNA asset) are
unchanged. Full outputs are the saved `persona-*-identity.json` files:

- [persona-halloween-identity.json](../../port_mounts/persona-halloween-identity.json)
- [persona-mhc-nr-identity.json](../../port_mounts/persona-mhc-nr-identity.json)
- [persona-skotukeda-identity.json](../../port_mounts/persona-skotukeda-identity.json)

### Log-derived missing selections

- **Halloween (3):** `WI_Eyebrows_L_Shaded`, `WI_Eyelashes_L_SlightCurl`,
  `WI_Hair_S_LowPonytail`.
- **MHC_NR (5):** `WI_Goatee_S_ChinStrap`, `WI_Eyebrows_S_FlatThin`,
  `WI_Eyelashes_S_Sparse`, `WI_Hair_M_SideSweptFringe`, `WI_Mustache_S_Curly`.
- **skotukeda (6):** `WI_DefaultGarment`, `WI_Beard_L_Messy`,
  `WI_Eyebrows_M_Slit`, `WI_Eyelashes_L_SlightCurl`, `WI_Hair_M_BobCurly`,
  `WI_Mustache_M_Gunslinger`.

`infer_log_slot_name` matches path components against slot names. It derives
`Hair` / `Eyebrows` / `Eyelashes`, but the `Beards` / `Mustaches` directory
spellings do not equal the `Beard` / `Mustache` slots, so those entries keep
`slot_name: null` (with a warning). They remain `source: editor_log` and
`resolved: false` either way.

## Authored look values (quick reference)

| | Halloween | MHC_NR | skotukeda |
| --- | --- | --- | --- |
| iris pattern | `Iris007` | `Iris008` | `Iris003` |
| eyelash type | `LongSlightCurl` | `ShortSparse` | `LongSlightCurl` |
| freckles density / mask | 0.116669 / `Type1` | 0.5 / `None` | 0.5 / `None` |
| skin roughness | 1.01975 | 1.06 | 1.15 |
| makeup eyes / blush / lips | `PandaSmudge` / `Apple` / `Hollywood` | `None` / `None` / `None` | `None` / `None` / `None` |
| assembly pipeline / quality | `Optimized` / `High` | `Cinematic` / `High` | `Optimized` / `High` |
| `name_override` | `Vanessa` | `MHC_NR` | `Vanessa` |

The full `foreplay.mhpkg-look/1` payload (skin, eyes, makeup, head model, face
evaluation, viewport, assembly, texture infos and internal collection) is the
authority; this table is a sanity-check sample only.

## Unset soft override paths (schema fix)

Halloween and skotukeda have authored texture-override labels whose soft
object path is unset:

```json
"texture_overrides": {
  "face": {"Basecolor": null, "Basecolor_Animated_CM1": null},
  "body": {}
}
```

UE Python reflection reports an unset `TSoftObjectPtr` value as `null`. The
Rust import stored the map values as `BTreeMap<String, String>`, so the first
Halloween `inspect --look` failed with:

```text
super-persona: look spec error: invalid reference-character look-settings JSON: invalid type: null, expected a string at line 1770 column 27
```

The fix makes the soft-object maps `BTreeMap<String, Option<String>>`
(`SkinTextureSoftSet.face` / `.body` and
`MaterialOverrideSet.skin` / `.teeth_and_eyes`). A null entry stays `None`; it
is not dropped, replaced by `""` or turned into a guessed path. The regression
test `null_override_soft_paths_are_retained_as_none` covers this shape.
MHC_NR's face overrides are set (`Ref/Base4K.Base4K`,
`Ref/Normal4K.Normal4K`) and it parsed before the fix. After the fix all three
`inspect --look --json` runs exit 0.

## Extraction procedure

1. Read each `.mhpkg` as ZIP without writing to it. `Manifest.json`'s
   `assetData.objectPath` gives the `/Game/...` mount path. Only these UAssets
   were staged into a fresh temporary UE project:

   | Package | Archive member -> staged `Content/` path |
   | --- | --- |
   | `halloween.mhpkg` | `Halloween.uasset` -> `Characters/Halloween.uasset` |
   | `mhc_nr.mhpkg` | `MHC_NR.uasset` -> `MyMetahumans/NR/MHC_NR.uasset`; `Ref/Base4K.uasset` -> `MyMetahumans/NR/Ref/Base4K.uasset`; `Ref/Normal4K.uasset` -> `MyMetahumans/NR/Ref/Normal4K.uasset` |
   | `skotukeda6.mhpkg` | `skotukeda.uasset` -> `Characters/skotukeda.uasset` |

   The projects live at `/tmp/metahuman-look-stage/<name>/<name>.uproject` and
   enable only `MetaHumanCharacter`, `PythonScriptPlugin` and
   `EditorScriptingUtilities`.
2. Run the existing
   [ue_persona_mhpkg_probe.py](../../scripts/ue_persona_mhpkg_probe.py) once
   per package through the UE 5.9 editor commandlet:

   ```sh
   MHPKG_LOOK_ASSET=/Game/Characters/Halloween \
   MHPKG_LOOK_OUTPUT=$PWD/port_mounts/persona-halloween-look.json \
   MHPKG_LOOK_EDITOR_LOG=/tmp/metahuman-look-stage/halloween-run.log \
   "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
     /tmp/metahuman-look-stage/halloween/halloween.uproject \
     -run=pythonscript -Script="$PWD/scripts/ue_persona_mhpkg_probe.py" \
     -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
     -DDC-ForceMemoryCache -ddc=NoZenLocalFallback \
     > /tmp/metahuman-look-stage/halloween-run.log 2>&1
   ```

   The other two runs use
   `MHPKG_LOOK_ASSET=/Game/MyMetahumans/NR/MHC_NR` and
   `MHPKG_LOOK_ASSET=/Game/Characters/skotukeda` with their matching project
   and output names.
3. Every command exited 0 and printed a
   `LogPython: MHPKG_LOOK_OK asset=... class=MetaHumanCharacter
   schema=foreplay.mhpkg-look/1 ...` line. Nothing was imported, built or
   saved. Each log has zero `Error:` lines; no package blocker or timeout
   occurred. Each commandlet took its normal UE startup window (about one to
   two minutes per package, including startup).

The probe records the engine version as
`5.9.0-61469031+++UE5+Release-5.9` for all three. Post-load
`Removing slot selection with missing item` warnings were captured through
`MHPKG_LOOK_EDITOR_LOG` into
`internal_collection.log_derived_missing_item_selections`.

The look JSON artifacts and their gzipped run logs are in `port_mounts/`:

| Package | Look JSON | Bytes | SHA-256 | Run log |
| --- | --- | ---: | --- | --- |
| Halloween | `persona-halloween-look.json` | 52,210 | `037f9dc2bfc12baa11548083546de87f6ba2582fbf70a8fc72da2d8f54b824e6` | `persona-halloween-look-run.log.gz` |
| MHC_NR | `persona-mhc-nr-look.json` | 39,781 | `9f329c2bafdf0d62eb743cf6929342b0b876048ee6660ea75e015e184e32ad9d` | `persona-mhc-nr-look-run.log.gz` |
| skotukeda | `persona-skotukeda-look.json` | 52,743 | `e2b5f25788cd9695a7f8fa0b36ac2c0bd0be94f67e8acfaf0652e48fcc6c070f` | `persona-skotukeda-look-run.log.gz` |

## Limits

- The look is authored settings only. It does not add geometry: all three
  still have 0 class DNA streams and 0 groom/outfit asset classes, and
  Halloween geometry still comes from the DCC DNA 2.5 export.
- Only the `Character` slot resolves. The other 125 collection items across
  the three packages (50 + 28 + 47) are unresolved null wardrobe references,
  so no hair, eyebrow, beard, eyelash, outfit or other style is a resolved
  selection. Letting palette availability stand in for a selected look would
  over-claim.
- `direct_object_references.head` / `.body` / `.face` remain null with the
  same three lookup errors as MC Tina; identity uses `internal_collection`.
- These are local reference evidence under git-ignored `port_mounts/`, not
  distributable or release assets.

## Reproduce the validation

```sh
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/halloween.mhpkg \
  --look port_mounts/persona-halloween-look.json --json

cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/mhc_nr.mhpkg \
  --look port_mounts/persona-mhc-nr-look.json --json

cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/skotukeda6.mhpkg \
  --look port_mounts/persona-skotukeda-look.json --json
```

`cargo test --locked -q -p foreplay-persona --lib mhpkg_look` covers the
parser and the null-override regression.
