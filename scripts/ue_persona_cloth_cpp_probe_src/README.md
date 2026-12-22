# ClothCppProbe — temporary UE 5.9 ChaosClothAsset collection probe

This is the source of the C++ commandlet that produced
`port_mounts/persona-mc-tina-cloth-cpp.json` and the flat mesh bundle
`port_mounts/persona-mc-tina-cloth-cpp-data.bin`. The findings and full
format description are in `docs/persona/mhpkg-cloth-cpp-findings.md`.

It is **not** a game module in this repository. It is copied into the staged
`/tmp/mc_tina_ue` project for a run; no Rust/Cargo file or asset is modified.

## Module files

| File | Purpose |
| --- | --- |
| `ClothCppProbe.cpp` / `.h` | `UClothCppProbeCommandlet`: loads `UChaosClothAsset`, walks `GetClothCollections()` and each `FCollectionClothConstFacade`, reports counts, patterns, sample points and block hashes; serializes mesh blocks. Optionally loads `UChaosOutfitAsset` through `UChaosClothAssetBase` to inspect its piece collections. |
| `ClothCppProbe.Build.cs` | Dependencies: `Core`, `CoreUObject`, `Engine`, `ChaosClothAssetEngine`, `ChaosClothAsset`, `ChaosOutfitAssetEngine`. |
| `mc_tinaEditor.Target.cs` / `mc_tina.Target.cs` | Temp project targets listing `GroomCppProbe` and `ClothCppProbe`. If the groom module is absent, remove its `ExtraModuleNames.Add` line. |

## Project setup and loading-phase gotcha

Copy `Source/ClothCppProbe` and the two target files into the staged project,
then add to `mc_tina.uproject`:

```json
"Plugins": [
  { "Name": "ChaosClothAsset", "Enabled": true },
  { "Name": "ChaosOutfitAsset", "Enabled": true }
],
"Modules": [
  { "Name": "GroomCppProbe", "Type": "Runtime", "LoadingPhase": "Default" },
  { "Name": "ClothCppProbe", "Type": "Runtime", "LoadingPhase": "PostDefault" }
]
```

Keeping the other existing plugins (MetaHumanCharacter, PythonScriptPlugin,
EditorScriptingUtilities, HairStrands) is required.

**`LoadingPhase: "Default"` fails for this module.** The module `.dylib`
depends on the ChaosClothAsset/ChaosOutfitAsset plugin binaries, but the
project's game modules are loaded in the Default phase before those plugin
modules; the engine reported
`The game module 'ClothCppProbe' could not be loaded` (`CouldNotBeLoadedByOS`).
The plugin modules were not yet in the log's loaded-module list. With
`LoadingPhase: "PostEngineInit"` the module loaded but the `-run=ClothCppProbe`
lookup happened first (`ClothCppProbeCommandlet looked like a commandlet, but
we could not find the class`). **`PostDefault` works**: plugin Default modules
are loaded, and the commandlet class is registered before the lookup.

The ChaosCloth/Outfit plugins' default modules do load in the log at Default
once PostDefault is used.

## Build

This machine needed the same sandbox workaround as the groom probe: a .NET
startup hook supplies a UBA trace, UBT is invoked with `-Session=local`,
`-UBARootDir=/tmp/mhpkg_uba_root`, `-NoUBA`, and a size-capped log. See
[`../ue_persona_groom_cpp_probe_src/README.md`](../ue_persona_groom_cpp_probe_src/README.md)
for the full explanation and the hook source. The build command is identical
apart from the project path:

```sh
DOTNET_STARTUP_HOOKS=/tmp/mhpkg_ubt_hook/UbtTraceHook.dll \
/Users/Shared/Epic\ Games/UE_5.9/Engine/Build/BatchFiles/Mac/Build.sh \
  mc_tinaEditor Mac Development -Project=/tmp/mc_tina_ue/mc_tina.uproject \
  -WaitMutex -FromMsBuild -NoLog -Session=local \
  -UBARootDir=/tmp/mhpkg_uba_root -NoUBA
```

The final build of this round succeeded (`Result: Succeeded`, 4.69 s in the
UBT local executor, 2 actions). It emits one harmless deprecation warning for
calling `GetClothCollections()` through a non-const `UChaosClothAsset*`
instead of the const overload.

## Run

`/tmp/mc_tina_ue/cloth_cpp_assets.txt` (package paths, one per line):

```text
/Game/Fab/MetaHuman_Casual_Shorts_01/ARCJ_SHORTS/CA_ARCJ_SHORTS
/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/Casual_M_Outfit/ClothAsset/CA_Casual_M_Outfit
/Game/Fab/Top_-_101/vivi_tt101/CA_tt101
```

`/tmp/mc_tina_ue/outfit_cpp_assets.txt` (optional outfit inspection):

```text
/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS
/Game/Fab/MetaOutfits_-_Casual_Wear_-_Male_Outfit/OA_Casual_M_Outfit
/Game/Fab/Top_-_101/vivi_tt101
```

Run:

```sh
cd /tmp/mc_tina_ue
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
  /tmp/mc_tina_ue/mc_tina.uproject -run=ClothCppProbe \
  -Out=/tmp/mhpkg_cloth_cpp_raw.txt \
  -AssetList=/tmp/mc_tina_ue/cloth_cpp_assets.txt \
  -OutfitList=/tmp/mc_tina_ue/outfit_cpp_assets.txt \
  -DataBin=/tmp/mhpkg_cloth_cpp_data.bin \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -DDC-ForceMemoryCache
```

The commandlet returns result 0 and prints `DONE 1`. `UnrealEditor-Cmd`
itself exits 1 because the engine warning summary includes the local Zen DDC
cache error and skeletal-mesh 12-bone-influence warnings (not commandlet
errors). The run took 0.85 s and peaked at 1917 MB physical memory.

The probe warms up with one `LoadObject` before the main loop
(`WARMUP ... 1`). This avoids the same first-lookup false-negative seen in the
groom C++ round; the exact cause remains unknown.

## Commandlet options

- `-Out=<tsv>` — required. Writes the analysis TSV.
- `-AssetList=<file>` — one `UChaosClothAsset` package path per line.
- `-OutfitList=<file>` — optional; one `UChaosOutfitAsset` package path per
  line. Loaded through the public `UChaosClothAssetBase::GetNumClothSimulationModels`,
  `GetClothSimulationModelName`, and `GetCollections` interface, because the
  override on `UChaosOutfitAsset` is private.
- `-DataBin=<file>` — optional. Writes all mesh blocks to one flat file.

## Output format

`script/ue_persona_cloth_cpp_probe.py` reads the TSV plus `DataBin` and writes
the JSON, text view and compact loader manifest. The raw TSV has:

- `COLLECTION <lod> valid=<0|1>`; `CLOTHCOUNTS <lod> hasRender=... hasSim=...
  hasData=... renderPatterns=... renderVertices=... renderFaces=...
  simPatterns=... simVertices2D=... simVertices3D=... simFaces=...`
- `RENDER_ARRAYS` / `SIM_ARRAYS`: actual array sizes after loading the
  collection.
- `RENDER_PATTERN` / `SIM_PATTERN`: per-pattern vertices/faces/offsets and
  the render material or sim fabric index. `fabricIndex` was -1 on all sim
  patterns in this run.
- `DATABLOCK <asset_index> <lod_index> <name> <byte_offset> <element_count>
  <byte_size> <kind> <fnv1a64>` for each of the 21 blocks per collection.
- `DATA_CHECKS`, `RENDER_BOUNDS`, `SIM3D_BOUNDS`, `SIM2D_BOUNDS` — direct
  checks/bounds from the arrays that were serialized.
- `OUTFIT_ASSET` / `OUTFIT_MODEL` / `OUTFIT_COLLECTION` /
  `OUTFIT_CLOTHCOUNTS` for the optional outfit inspection (counts only; no
  outfit data is dumped because its collections have the same counts as the
  matching cloth asset).
- `DATABIN <path> <bytes>`, `DATABIN_OK 1`, `DONE 1`.

The block names and element types are declared in
`scripts/ue_persona_cloth_cpp_probe.py`; the canonical loader description is
the generated `persona-mc-tina-cloth-cpp-manifest.json` and the
`mhpkg-cloth-cpp-findings.md` format section. 21 blocks exist per collection:
11 render blocks and 10 sim blocks (all 10 sim blocks have count 0 when the
collection has no sim data).

Note that `GetClothCollections()` is an array with one entry per LOD in this
asset family. In `ClothCppProbe` the output field is `lod_index`. The
`CA_Casual_M_Outfit` asset has four collections (LOD 0..3); the other two
assets have one each, so there are six collections total.
